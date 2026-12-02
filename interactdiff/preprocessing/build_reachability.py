from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from interactdiff.preprocessing.reachability import (
    load_rectangles, project_coordinates, rectangle_distance, build_reachable_sets, vocabulary_hash,
)
from interactdiff.utils.agent_split import deterministic_agent_partition


def moving_pairs(frame, non_heldout_ids, origin, train_end, val_end, sampling_minutes):
    """Sort within agent; discard gaps, stationary cells, holdouts and boundary pairs."""
    frame = frame[frame.agent_id.isin(non_heldout_ids)].sort_values(["agent_id", "step"])
    previous = frame.shift(1)
    exact = ((frame.agent_id == previous.agent_id) & (frame.step - previous.step == 1)
        & (frame.time_ns - previous.time_ns == sampling_minutes * 60 * 10**9)
        & (frame.cell != previous.cell))
    relative, prior = frame.step - origin, previous.step - origin
    masks = {"train": exact & (prior >= 0) & (relative < train_end),
             "val": exact & (prior >= train_end) & (relative < val_end)}
    results = {}
    for split, mask in masks.items():
        now, prev = frame.loc[mask], previous.loc[mask]
        results[split] = (np.linalg.norm(now[["x", "y"]].to_numpy() - prev[["x", "y"]].to_numpy(), axis=1),
            prev.cell.to_numpy(dtype=np.int32), now.cell.to_numpy(dtype=np.int32))
    return results


def main():
    parser = argparse.ArgumentParser(description="Training-only geometric reachability (held-out agents excluded)")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--assignments", type=Path, help="Quadtree point assignments CSV")
    parser.add_argument("--split", choices=["train"], default="train")
    parser.add_argument("--reachability-quantile", type=float, default=.95)
    parser.add_argument("--train-days", type=int, default=20)
    parser.add_argument("--val-days", type=int, default=5)
    parser.add_argument("--heldout-agent-ratio", type=float, default=.2,
                        help="Use the same heldout ratio as model training.")
    parser.add_argument("--agent-split-seed", type=int, default=42)
    parser.add_argument("--sampling-interval-minutes", type=int, default=5)
    parser.add_argument("--coordinate-system", choices=["projected-meters", "lonlat"], required=True)
    parser.add_argument("--chunk-size", type=int, default=400000)
    args = parser.parse_args()
    if not 0 < args.reachability_quantile <= 1:
        parser.error("reachability quantile must be in (0,1]")
    started = time.perf_counter()
    tokens, leaves, rectangles = load_rectangles(args.data_dir)
    latitude = float(rectangles[:, [1,3]].mean()) if args.coordinate_system == "lonlat" else 0.0
    rectangles = np.concatenate([project_coordinates(rectangles[:, :2], args.coordinate_system, latitude),
        project_coordinates(rectangles[:, 2:], args.coordinate_system, latitude)], axis=1)
    runs = pd.read_csv(args.data_dir / "trajectory_cell_runs.csv.gz", usecols=["agent_id", "start_step"])
    non_heldout, heldout = deterministic_agent_partition(runs.agent_id.unique(), args.heldout_agent_ratio, args.agent_split_seed)
    origin = int(runs.start_step.min())
    del runs
    day_steps = 1440 // args.sampling_interval_minutes
    train_end, val_end = args.train_days * day_steps, (args.train_days + args.val_days) * day_steps
    summary = json.loads((args.data_dir / "summary.json").read_text())
    assignments = args.assignments or Path(summary["input"]["assignments_file"])
    if args.assignments is None and not assignments.is_absolute():
        assignments = args.data_dir / assignments
    if not assignments.is_file():
        parser.error(f"Missing point assignments at {assignments}. Provide --assignments.")
    leaf_to_cell = dict(zip(leaves, tokens))
    accumulated = {split: [[],[],[]] for split in ("train", "val")}
    carry = pd.DataFrame()
    last_min = None
    columns = ["step", "simulation_time", "agent_id", "x", "y", "leaf_id"]
    for chunk_idx, chunk in enumerate(pd.read_csv(assignments, usecols=columns, chunksize=args.chunk_size)):
        if not chunk.step.is_monotonic_increasing or (last_min is not None and int(chunk.step.min()) < last_min):
            raise ValueError("Assignment rows must be globally time-sorted; refusing to miss cross-chunk neighbors")
        last_min = int(chunk.step.max())
        chunk = chunk[(chunk.step < origin + val_end) & chunk.agent_id.isin(non_heldout)].copy()
        if len(chunk):
            timestamps = pd.to_datetime(chunk.simulation_time).to_numpy(dtype="datetime64[ns]")
            chunk["time_ns"] = timestamps.astype(np.int64)
            chunk["cell"] = chunk.leaf_id.map(leaf_to_cell)
            if chunk.cell.isna().any(): raise ValueError("Assignment cell not in model vocabulary")
            chunk[["x", "y"]] = project_coordinates(chunk[["x", "y"]], args.coordinate_system, latitude)
            combined = pd.concat([carry, chunk], ignore_index=True).sort_values(["agent_id", "step"])
            if combined.duplicated(["agent_id", "step"]).any():
                raise ValueError("Duplicate agent observations at the same timestamp")
            for split, arrays in moving_pairs(combined, non_heldout, origin, train_end, val_end, args.sampling_interval_minutes).items():
                for parts, values in zip(accumulated[split], arrays): parts.append(values)
            carry = combined.groupby("agent_id", sort=False).tail(1)
        if chunk_idx % 10 == 0:
            print(f"assignment_chunks={chunk_idx+1} elapsed_seconds={time.perf_counter()-started:.1f}", flush=True)
        if last_min >= origin + val_end:
            break  # test observations are never used
    arrays = {split: [np.concatenate(parts) if parts else np.empty(0) for parts in values]
              for split, values in accumulated.items()}
    if not len(arrays["train"][0]): raise ValueError("No training movement pairs")
    threshold = float(np.quantile(arrays["train"][0], args.reachability_quantile))
    metadata = dict(reachability_quantile=args.reachability_quantile,
        sampling_interval_minutes=args.sampling_interval_minutes, training_split_only=True,
        data_dir=str(args.data_dir.resolve()), vocabulary_sha256=vocabulary_hash(args.data_dir),
        train_days=args.train_days, val_days=args.val_days, time_origin_step=origin,
        heldout_agent_ratio=args.heldout_agent_ratio, agent_split_seed=args.agent_split_seed,
        non_heldout_agent_ids=sorted(non_heldout), heldout_agent_ids=sorted(heldout),
        coordinate_system=args.coordinate_system, distance_units="meters", reference_latitude=latitude,
        geometry_scope="unchanged model-vocabulary quadtree leaves", assignments_file=str(assignments))
    cache = build_reachable_sets(tokens, rectangles, threshold, metadata)
    row_lookup = np.full(int(tokens.max()) + 1, -1, dtype=int)
    row_lookup[tokens] = np.arange(len(tokens))
    for split, (distances, source, dest) in arrays.items():
        cache.metadata[f"{split}_moving_pairs"] = len(distances)
        dmin = rectangle_distance(rectangles[row_lookup[source]], rectangles[row_lookup[dest]])
        cache.metadata[f"{split}_transition_coverage"] = float(np.mean(dmin <= threshold)) if len(dmin) else None
    cache.metadata["preprocessing_seconds"] = time.perf_counter() - started
    cache.save(args.output)
    print(json.dumps({key: value for key, value in cache.metadata.items() if not key.endswith("agent_ids")}, indent=2), flush=True)
    print(f"Saved {args.output} and {args.output.with_suffix('.json')}", flush=True)


if __name__ == "__main__":
    main()
