"""Score reachable multi-path forecasts from a trained InteractDiff checkpoint."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from interactdiff.data.event_dataset import EventTrajectoryDataset
from interactdiff.evaluate import interaction_eval_from_dense
from interactdiff.evaluation.scenario_interactions import PROTOCOL, WindowScenarioMetrics, aggregate_windows
from interactdiff.inference.interactdiff_pp_decoder import InteractDiffPPDecoder
from interactdiff.preprocessing.reachability import ReachabilityCache, vocabulary_hash
from interactdiff.probabilistic.scenarios import interactions_from_scenario, sampled_scenarios
from interactdiff.sample import load_checkpoint
from interactdiff.utils.cell_geometry import CellGeometry, load_cell_metadata, set_default_geometry


def validate_inputs(config, cache, data_dir):
    fingerprint = vocabulary_hash(data_dir)
    checkpoint_fingerprint = config.get("vocabulary_sha256")
    if checkpoint_fingerprint is None:
        original_data = Path(config.get("data_dir", ""))
        if not (original_data / "cell_vocabulary.csv").is_file():
            raise ValueError("This checkpoint predates vocabulary fingerprints. Supply its original training vocabulary.")
        checkpoint_fingerprint = vocabulary_hash(original_data)
    if fingerprint != cache.metadata.get("vocabulary_sha256") or fingerprint != checkpoint_fingerprint:
        raise ValueError("Checkpoint, cache, and input dataset must use the same cell vocabulary")
    if not cache.metadata.get("training_split_only"):
        raise ValueError("Use a reachability cache fitted on movements in the training split")
    if cache.metadata.get("sampling_interval_minutes") != 5:
        raise ValueError("The reachability cache must use the dataset's five-minute sampling interval")
    fields = dict(train_days=20, val_days=5, heldout_agent_ratio=0.0, agent_split_seed=42)
    for field, default in fields.items():
        fields[field] = config.get(field, default)
        if fields[field] != cache.metadata.get(field):
            raise ValueError(f"Checkpoint and cache disagree on {field}")
    return fields


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--reachability-cache", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--test-agent-partition", choices=("non_heldout", "heldout"), default="non_heldout")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--anchor-stride", type=int, default=36)
    parser.add_argument("--max-windows", type=int)
    parser.add_argument("--num-scenarios", type=int, default=100)
    parser.add_argument("--scenario-seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.num_scenarios < 1 or (args.max_windows is not None and args.max_windows < 1):
        parser.error("Scenario and window counts must be positive")

    model, config = load_checkpoint(args.checkpoint, torch.device(args.device))
    cache = ReachabilityCache.load(args.reachability_cache)
    split = validate_inputs(config, cache, args.data_dir)
    dataset = EventTrajectoryDataset(
        args.data_dir, horizon_steps=model.horizon_steps, past_event_len=model.past_event_len,
        future_event_slots=model.future_event_slots, anchor_stride=args.anchor_stride, split="test",
        test_agent_partition=args.test_agent_partition, **split,
    )
    if dataset.real_data_protocol:
        parser.error("InteractDiff++ uses the five-minute trajectory protocol")
    if args.test_agent_partition == "heldout" and not dataset.heldout_agent_ids:
        parser.error("Heldout evaluation requires a positive heldout ratio")
    if not len(dataset):
        parser.error("The requested split contains no forecast windows")
    if (dataset.time_origin_step != cache.metadata.get("time_origin_step") or
            dataset.non_heldout_agent_ids != set(cache.metadata["non_heldout_agent_ids"]) or
            dataset.heldout_agent_ids != set(cache.metadata["heldout_agent_ids"])):
        raise ValueError("Test data and reachability cache have different time origins or agent cohorts")
    set_default_geometry(CellGeometry(load_cell_metadata(args.data_dir)))
    windows = defaultdict(list)
    for index, sample in enumerate(dataset):
        windows[int(sample["window_id"])].append(index)
    origins = sorted(windows)[:args.max_windows]
    decoder = InteractDiffPPDecoder(model, cache)
    greedy_dense, top1_dense, targets = [], [], []
    greedy_remaining, top1_remaining, target_remaining = [], [], []
    observations = []
    total_paths = best_of_correct = 0
    greedy_seconds = path_seconds = scoring_seconds = 0.0
    for origin in origins:
        paths, truth = {}, {}
        loader = DataLoader(Subset(dataset, windows[origin]), batch_size=args.batch_size)
        for batch in loader:
            start = perf_counter()
            greedy = model.sample_batch(batch, return_event_tokens=True)
            greedy_seconds += perf_counter() - start
            start = perf_counter()
            hypotheses = decoder.sample_batch(batch, baseline=greedy)
            path_seconds += perf_counter() - start
            greedy_dense.append(greedy["predicted_dense_cells"])
            greedy_remaining.append(greedy["predicted_remaining_current_dwell_steps"])
            targets.append(batch["target_dense_cells"])
            target_remaining.append(batch["remaining_current_dwell_steps"])
            for agent, observed, candidates in zip(batch["agent_id"].tolist(), batch["target_dense_cells"], hypotheses):
                if agent in paths:
                    raise ValueError(f"Duplicate sample for agent {agent} at window {origin}")
                paths[agent], truth[agent] = candidates, observed.numpy()
                top1_dense.append(candidates[0].dense_trajectory)
                top1_remaining.append(candidates[0].remaining_dwell)
                best_of_correct += any(np.array_equal(path.dense_trajectory, truth[agent]) for path in candidates)
                total_paths += len(candidates)

        start = perf_counter()
        scorer = WindowScenarioMetrics(interactions_from_scenario(truth, origin + 1), args.num_scenarios)
        seed = np.random.SeedSequence([args.scenario_seed, origin])
        for scenario, _ in sampled_scenarios(paths, args.num_scenarios, seed):
            scorer.observe(interactions_from_scenario(scenario, origin + 1))
        observations.append(dict(window=origin, **scorer.totals()))
        scoring_seconds += perf_counter() - start
        print(f"scored_windows={len(observations)}/{len(origins)} origin={origin}", flush=True)

    evaluated = Subset(dataset, [index for origin in origins for index in windows[origin]])
    truth = torch.cat(targets)
    reference_remaining = torch.cat(target_remaining)

    def deterministic_scores(predicted, remaining):
        return dict(
            trajectory_exact_sequence_accuracy=float((predicted == truth).all(-1).float().mean()),
            remaining_current_dwell_mae=float((remaining - reference_remaining).abs().float().mean()),
            **interaction_eval_from_dense(evaluated, predicted, min_overlap_steps=1),
        )

    baseline = deterministic_scores(torch.cat(greedy_dense), torch.cat(greedy_remaining))
    top1 = deterministic_scores(torch.tensor(np.stack(top1_dense)), torch.tensor(top1_remaining))
    summary = dict(
        interaction_metrics_protocol=PROTOCOL, candidate_protocol="gt_union_generated",
        model_seed=config.get("seed"), scenario_seed=args.scenario_seed,
        split=f"test_{args.test_agent_partition}", num_windows=len(origins), num_instances=len(truth),
        num_scenarios=args.num_scenarios, reachability_quantile=cache.metadata["reachability_quantile"],
        baseline=baseline, top1=top1, cell_probability_scope="reachable_set_plus_EOS",
        trajectory=dict(traj_acc_top1=top1["trajectory_exact_sequence_accuracy"],
                        traj_acc_at_xi=best_of_correct / len(truth), mean_unique_paths=total_paths / len(truth)),
        runtime=dict(greedy_seconds=greedy_seconds, path_decoding_seconds=path_seconds,
                     scenario_and_scoring_seconds=scoring_seconds),
        **aggregate_windows(observations),
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"Saved {args.output_json}")


if __name__ == "__main__":
    main()
