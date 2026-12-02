"""Evaluate greedy trajectories and location-aware interaction scores."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from interactdiff.data.event_dataset import DEFAULT_DATA_DIR, EventTrajectoryDataset, dataset_diagnostics
from interactdiff.data.toy_events import ToyConfig, ToyEventDataset
from interactdiff.evaluation.interactions import InteractionMetrics
from interactdiff.sample import load_checkpoint
from interactdiff.utils.cell_geometry import CellGeometry, load_cell_metadata, set_default_geometry
from interactdiff.utils.event_expand import events_to_intervals
from interactdiff.utils.interaction import construct_interactions
from interactdiff.utils.metrics import dense_exact_sequence_accuracy, dwell_duration_mae


def interaction_eval_from_dense(
    dataset,
    pred_dense: torch.Tensor,
    min_overlap_steps: int,
    weak_parent_levels: int = 1,
) -> dict:
    if len(dataset) != len(pred_dense):
        raise ValueError("Predictions must align with the evaluation samples")
    windows = defaultdict(list)
    for index, sample in enumerate(dataset):
        windows[int(sample["anchor_timestamp"])].append((index, sample))

    metrics = InteractionMetrics(relations=("all", "strong", "weak"))
    for anchor, rows in sorted(windows.items()):
        predicted, truth = {}, {}
        for index, sample in rows:
            agent_id = int(sample["agent_id"])
            target = sample["target_dense_cells"]
            if agent_id in truth:
                raise ValueError(f"Duplicate sample for agent {agent_id} at forecast origin {anchor}")
            if len(pred_dense[index]) != len(target):
                raise ValueError("Predicted and target forecast horizons differ")
            predicted[agent_id] = events_to_intervals(agent_id, anchor + 1, pred_dense[index].tolist())
            truth[agent_id] = events_to_intervals(agent_id, anchor + 1, target.tolist())
        pred_events = construct_interactions(predicted, min_overlap_steps, weak_parent_levels=weak_parent_levels)
        true_events = construct_interactions(truth, min_overlap_steps, weak_parent_levels=weak_parent_levels)
        metrics.observe(anchor, truth, pred_events, true_events, len(rows[0][1]["target_dense_cells"]))

    result = metrics.result()
    # Existing trajectory tables use these aliases for the location-aware scores.
    for relation in ("all", "strong", "weak"):
        prefix = "" if relation == "all" else f"{relation}_"
        for key in ("precision", "recall", "f1", "order_kendall_tau", "order_spearman_rho", "order_matched_count"):
            result[f"{prefix}interaction_{key}"] = result[f"{relation}_location_{key}"]
        for kind in ("predicted", "true"):
            result[f"{prefix}num_{kind}_interactions"] = result[f"{relation}_location_num_{kind}"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--toy", action="store_true")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--anchor-stride", type=int, default=36)
    parser.add_argument("--max-agents", type=int)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--train-days", type=int)
    parser.add_argument("--val-days", type=int)
    parser.add_argument("--split", choices=("train", "val", "test", "all"), default="test")
    parser.add_argument("--test-agent-partition", choices=("non_heldout", "heldout", "all"), default="non_heldout")
    parser.add_argument("--min-overlap-steps", type=int, default=1)
    parser.add_argument("--weak-parent-levels", type=int, default=1)
    parser.add_argument("--denoise-steps", type=int)
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    model, cfg = load_checkpoint(args.checkpoint, torch.device(args.device), None if args.toy else args.data_dir)
    lengths = {key: cfg[key] for key in ("horizon_steps", "past_event_len", "future_event_slots")}
    if args.toy:
        dataset = ToyEventDataset(ToyConfig(**lengths))
    else:
        dataset = EventTrajectoryDataset(
            args.data_dir, **lengths, split=args.split, anchor_stride=args.anchor_stride,
            max_agents=args.max_agents, max_samples=args.max_samples,
            train_days=args.train_days if args.train_days is not None else cfg.get("train_days", 20),
            val_days=args.val_days if args.val_days is not None else cfg.get("val_days", 5),
            heldout_agent_ratio=cfg.get("heldout_agent_ratio", 0.0),
            agent_split_seed=cfg.get("agent_split_seed", 42),
            test_agent_partition=args.test_agent_partition,
        )
        set_default_geometry(CellGeometry(load_cell_metadata(args.data_dir)))
    if not len(dataset):
        parser.error("The requested split contains no forecast windows")

    predicted, target, remain, target_remain = [], [], [], []
    loader = DataLoader(dataset, batch_size=args.batch_size)
    for number, batch in enumerate(loader, 1):
        output = model.sample_batch(batch, denoise_steps=args.denoise_steps)
        predicted.append(output["predicted_dense_cells"])
        remain.append(output["predicted_remaining_current_dwell_steps"])
        target.append(batch["target_dense_cells"])
        target_remain.append(batch["remaining_current_dwell_steps"])
        if args.progress_every > 0 and number % args.progress_every == 0:
            print(f"prediction_batches={number}/{len(loader)}", flush=True)

    predicted, target = torch.cat(predicted), torch.cat(target)
    remain, target_remain = torch.cat(remain), torch.cat(target_remain)
    metrics = dict(
        trajectory_exact_sequence_accuracy=dense_exact_sequence_accuracy(predicted, target, model.horizon_steps),
        remaining_current_dwell_mae=dwell_duration_mae(remain, target_remain),
        remaining_current_dwell_accuracy=(remain == target_remain).float().mean().item(),
    )
    if getattr(dataset, "real_data_protocol", {}).get("window_storage") == "grid":
        from interactdiff.evaluation.real_data import evaluate_trajectories

        if (args.min_overlap_steps, args.weak_parent_levels) != (1, 1):
            parser.error("The provided grid truth uses one-step contacts and immediate quadtree parents")
        metrics.update(evaluate_trajectories(dataset, predicted.numpy(), args.data_dir))
    else:
        metrics.update(interaction_eval_from_dense(dataset, predicted, args.min_overlap_steps, args.weak_parent_levels))
        if not args.toy:
            metrics["diagnostics"] = dataset_diagnostics(dataset)
    text = json.dumps(metrics, indent=2, sort_keys=True, allow_nan=False)
    print(text)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text + "\n")


if __name__ == "__main__":
    main()
