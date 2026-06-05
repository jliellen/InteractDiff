from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from interactdiff.data.event_dataset import DEFAULT_DATA_DIR, EventTrajectoryDataset, dataset_diagnostics
from interactdiff.data.toy_events import ToyConfig, ToyEventDataset
from interactdiff.sample import load_model
from interactdiff.utils.cell_geometry import CellGeometry, load_cell_metadata, set_default_geometry
from interactdiff.utils.event_expand import events_to_intervals
from interactdiff.utils.interaction import construct_interactions
from interactdiff.utils.metrics import (
    dense_exact_sequence_accuracy,
    dwell_duration_mae,
    kendall_tau_location_order,
    matched_location_order_count,
    spearman_location_order,
)


def load_prediction_model(checkpoint_path: str | Path, device: torch.device):
    ckpt = torch.load(checkpoint_path, map_location=device)
    return load_model(checkpoint_path, device), ckpt["config"]


def build_dataset(args, cfg=None):
    horizon_steps = int(cfg.get("horizon_steps", args.horizon_steps)) if cfg else args.horizon_steps
    past_event_len = int(cfg.get("past_event_len", args.past_event_len)) if cfg else args.past_event_len
    future_event_slots = int(cfg.get("future_event_slots", args.future_event_slots)) if cfg else args.future_event_slots
    if args.toy:
        return ToyEventDataset(
            ToyConfig(
                horizon_steps=horizon_steps,
                past_event_len=past_event_len,
                future_event_slots=future_event_slots,
            )
        )
    return EventTrajectoryDataset(
        data_dir=args.data_dir,
        horizon_steps=horizon_steps,
        past_event_len=past_event_len,
        future_event_slots=future_event_slots,
        anchor_stride=args.anchor_stride,
        max_agents=args.max_agents,
        max_samples=args.max_samples,
        split=args.split,
        train_days=args.train_days,
        val_days=args.val_days,
    )


def move_batch(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def model_predictions(
    model,
    loader,
    device,
    denoise_steps: int | None = None,
    progress_every: int = 100,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    pred_dense = []
    true_dense = []
    pred_remain = []
    true_remain = []
    start_time = time.time()
    total_batches = len(loader)
    for batch_idx, batch in enumerate(loader, start=1):
        batch_device = move_batch(batch, device)
        if denoise_steps is None:
            pred = model.sample_batch(batch_device)
        else:
            pred = model.sample_batch(batch_device, denoise_steps=denoise_steps)
        pred_dense.append(pred["predicted_dense_cells"])
        true_dense.append(batch["target_dense_cells"].cpu())
        pred_remain.append(pred["predicted_remaining_current_dwell_steps"])
        true_remain.append(batch["remaining_current_dwell_steps"].cpu())
        if progress_every > 0 and (batch_idx == 1 or batch_idx % progress_every == 0 or batch_idx == total_batches):
            elapsed = time.time() - start_time
            rate = batch_idx / max(elapsed, 1e-6)
            remaining = (total_batches - batch_idx) / max(rate, 1e-6)
            print(
                f"prediction_batches={batch_idx}/{total_batches} "
                f"elapsed_min={elapsed / 60:.1f} eta_min={remaining / 60:.1f}",
                flush=True,
            )
    return (
        torch.cat(pred_dense, dim=0),
        torch.cat(true_dense, dim=0),
        torch.cat(pred_remain, dim=0),
        torch.cat(true_remain, dim=0),
    )


def _prefixed(metrics: dict, prefix: str) -> dict:
    return {f"{prefix}_{key}": value for key, value in metrics.items()}


def _filter_interaction_type(events: list[dict], interaction_type: str) -> list[dict]:
    return [event for event in events if event.get("interaction_type") == interaction_type]


def _interaction_edge_key(event: dict, step: int, include_type: bool = True, include_cells: bool = True) -> tuple:
    key = (
        int(event["agent_u"]),
        int(event["agent_v"]),
        int(step),
    )
    if include_type:
        key += (str(event.get("interaction_type", "")),)
    if include_cells:
        key += (int(event.get("cell_u", -1)), int(event.get("cell_v", -1)))
    return key


def _interaction_edge_set(
    events: list[dict],
    include_type: bool = True,
    include_cells: bool = True,
) -> set[tuple]:
    edges = set()
    for event in events:
        for step in range(int(event["start_step"]), int(event["end_step"]) + 1):
            edges.add(
                _interaction_edge_key(
                    event,
                    step,
                    include_type=include_type,
                    include_cells=include_cells,
                )
            )
    return edges


def _interaction_edge_precision_recall_f1(
    predicted: list[dict],
    truth: list[dict],
    include_type: bool = True,
    include_cells: bool = True,
) -> dict:
    pred_set = _interaction_edge_set(
        predicted,
        include_type=include_type,
        include_cells=include_cells,
    )
    true_set = _interaction_edge_set(
        truth,
        include_type=include_type,
        include_cells=include_cells,
    )
    tp = len(pred_set & true_set)
    precision = tp / len(pred_set) if pred_set else 0.0
    recall = tp / len(true_set) if true_set else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "interaction_precision": precision,
        "interaction_recall": recall,
        "interaction_f1": f1,
        "num_predicted_interactions": len(pred_set),
        "num_true_interactions": len(true_set),
    }


def interaction_eval_from_dense(
    dataset,
    pred_dense: torch.Tensor,
    min_overlap_steps: int,
    weak_parent_levels: int = 1,
) -> dict:
    pred_by_window = defaultdict(lambda: defaultdict(list))
    true_by_window = defaultdict(lambda: defaultdict(list))
    for idx, sample in enumerate(dataset):
        window_id = int(sample["window_id"])
        agent_id = int(sample["agent_id"])
        start_step = int(sample["anchor_timestamp"]) + 1
        pred_by_window[window_id][agent_id].extend(
            events_to_intervals(agent_id, start_step, pred_dense[idx].tolist())
        )
        true_by_window[window_id][agent_id].extend(
            events_to_intervals(agent_id, start_step, sample["target_dense_cells"].tolist())
        )
    all_pred = []
    all_true = []
    for window_id in sorted(set(pred_by_window) | set(true_by_window)):
        all_pred.extend(
            construct_interactions(
                pred_by_window[window_id],
                min_overlap_steps=min_overlap_steps,
                weak_parent_levels=weak_parent_levels,
            )
        )
        all_true.extend(
            construct_interactions(
                true_by_window[window_id],
                min_overlap_steps=min_overlap_steps,
                weak_parent_levels=weak_parent_levels,
            )
        )
    metrics = _interaction_edge_precision_recall_f1(
        all_pred,
        all_true,
        include_type=True,
        include_cells=True,
    )
    metrics["interaction_order_kendall_tau"] = kendall_tau_location_order(
        all_pred,
        all_true,
        include_type=True,
        include_cells=True,
    )
    metrics["interaction_order_spearman_rho"] = spearman_location_order(
        all_pred,
        all_true,
        include_type=True,
        include_cells=True,
    )
    metrics["interaction_order_matched_count"] = matched_location_order_count(
        all_pred,
        all_true,
        include_type=True,
        include_cells=True,
    )
    pred_strong = _filter_interaction_type(all_pred, "strong")
    true_strong = _filter_interaction_type(all_true, "strong")
    pred_weak = _filter_interaction_type(all_pred, "weak")
    true_weak = _filter_interaction_type(all_true, "weak")
    metrics.update(
        _prefixed(
            _interaction_edge_precision_recall_f1(
                pred_strong,
                true_strong,
                include_type=True,
                include_cells=True,
            ),
            "strong",
        )
    )
    metrics["strong_interaction_order_kendall_tau"] = kendall_tau_location_order(
        pred_strong,
        true_strong,
        include_type=True,
        include_cells=True,
    )
    metrics["strong_interaction_order_spearman_rho"] = spearman_location_order(
        pred_strong,
        true_strong,
        include_type=True,
        include_cells=True,
    )
    metrics["strong_interaction_order_matched_count"] = matched_location_order_count(
        pred_strong,
        true_strong,
        include_type=True,
        include_cells=True,
    )
    metrics.update(
        _prefixed(
            _interaction_edge_precision_recall_f1(
                pred_weak,
                true_weak,
                include_type=True,
                include_cells=True,
            ),
            "weak",
        )
    )
    metrics["weak_interaction_order_kendall_tau"] = kendall_tau_location_order(
        pred_weak,
        true_weak,
        include_type=True,
        include_cells=True,
    )
    metrics["weak_interaction_order_spearman_rho"] = spearman_location_order(
        pred_weak,
        true_weak,
        include_type=True,
        include_cells=True,
    )
    metrics["weak_interaction_order_matched_count"] = matched_location_order_count(
        pred_weak,
        true_weak,
        include_type=True,
        include_cells=True,
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate event-level forecasting and interaction postprocess")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--toy", action="store_true", help="Run on the small built-in toy dataset.")
    parser.add_argument("--horizon-steps", type=int, default=10)
    parser.add_argument("--past-event-len", type=int, default=16)
    parser.add_argument("--future-event-slots", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--anchor-stride", type=int, default=10)
    parser.add_argument("--max-agents", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--train-days", type=int, default=20)
    parser.add_argument("--val-days", type=int, default=5)
    parser.add_argument("--split", choices=["train", "val", "test", "all"], default="test")
    parser.add_argument("--interaction-radius", type=float, default=None, help="Deprecated; weak interactions now use quadtree parent neighbors.")
    parser.add_argument(
        "--min-overlap-steps",
        type=int,
        default=1,
        help="Minimum overlap in 5-minute steps. Default 1 equals 5 minutes.",
    )
    parser.add_argument("--weak-parent-levels", type=int, default=1)
    parser.add_argument("--output-json", default=None)
    parser.add_argument(
        "--denoise-steps",
        type=int,
        default=None,
        help="Override diffusion denoising steps for checkpoint models. Default uses checkpoint config.",
    )
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    model, cfg = load_prediction_model(args.checkpoint, device)

    dataset = build_dataset(args, cfg)
    horizon_steps = int(cfg.get("horizon_steps", args.horizon_steps))
    if not args.toy:
        try:
            set_default_geometry(CellGeometry(load_cell_metadata(args.data_dir)))
        except Exception as exc:
            print(f"warning: could not load cell geometry, same-cell-only interactions will be used: {exc}")

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    pred_dense, true_dense, pred_remain, true_remain = model_predictions(
        model,
        loader,
        device,
        denoise_steps=args.denoise_steps,
        progress_every=args.progress_every,
    )

    metrics = {
        "trajectory_exact_sequence_accuracy": dense_exact_sequence_accuracy(
            pred_dense,
            true_dense,
            horizon_steps,
        ),
        "remaining_current_dwell_mae": dwell_duration_mae(pred_remain, true_remain),
    }
    metrics.update(
        interaction_eval_from_dense(
            dataset,
            pred_dense,
            min_overlap_steps=args.min_overlap_steps,
            weak_parent_levels=args.weak_parent_levels,
        )
    )
    if hasattr(dataset, "samples") and not args.toy:
        metrics.update({"diagnostics": dataset_diagnostics(dataset)})
    text = json.dumps(metrics, indent=2, sort_keys=True)
    print(text)
    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text + "\n")


if __name__ == "__main__":
    main()
