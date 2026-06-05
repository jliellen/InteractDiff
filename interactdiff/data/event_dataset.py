from __future__ import annotations

import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import torch
from torch.utils.data import Dataset

from interactdiff.data.event_builder import (
    build_future_events_from_anchor,
    build_past_events_from_anchor,
    pad_or_truncate_departure_events,
)
from interactdiff.utils.duration_bins import duration_to_bin


DEFAULT_DATA_DIR = Path("data/full")
STEPS_PER_DAY = 288


def read_cell_vocab(data_dir: str | Path) -> dict:
    path = Path(data_dir) / "cell_vocabulary.csv"
    max_cell = 0
    rows = []
    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            token = int(row["cell_token"])
            max_cell = max(max_cell, token)
            rows.append(row)
    return {
        "max_cell_token": max_cell,
        "pad_cell_id": 0,
        "mask_cell_id": max_cell + 1,
        "num_cell_tokens": max_cell + 2,
        "rows": rows,
    }


def load_run_sequences(
    data_dir: str | Path,
    max_agents: Optional[int] = None,
) -> Dict[int, dict]:
    path = Path(data_dir) / "trajectory_cell_runs.csv.gz"
    grouped: Dict[int, List[dict]] = defaultdict(list)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            trajectory_id = int(row["trajectory_id"])
            grouped[trajectory_id].append(row)

    sequences: Dict[int, dict] = {}
    for idx, (trajectory_id, rows) in enumerate(sorted(grouped.items())):
        if max_agents is not None and idx >= max_agents:
            break
        rows.sort(key=lambda r: int(r["run_index"]))
        cells: List[int] = []
        start_step = int(rows[0]["start_step"])
        timestamps: List[str] = []
        for row in rows:
            observations = int(row["observations"])
            cells.extend([int(row["cell_token"])] * observations)
            timestamps.extend([row.get("start_time", "")] * observations)
        sequences[trajectory_id] = {
            "agent_id": int(rows[0]["agent_id"]),
            "trajectory_id": trajectory_id,
            "start_step": start_step,
            "cells": cells,
            "timestamps": timestamps,
        }
    return sequences


class EventTrajectoryDataset(Dataset):
    def __init__(
        self,
        data_dir: str | Path = DEFAULT_DATA_DIR,
        horizon_steps: int = 10,
        past_event_len: int = 16,
        future_event_slots: int = 5,
        anchor_stride: int = 10,
        max_agents: Optional[int] = None,
        max_samples: Optional[int] = None,
        split: str = "train",
        train_days: int = 20,
        val_days: int = 5,
        steps_per_day: int = STEPS_PER_DAY,
    ):
        self.data_dir = Path(data_dir)
        self.horizon_steps = int(horizon_steps)
        self.past_event_len = int(past_event_len)
        self.future_event_slots = int(future_event_slots)
        self.anchor_stride = int(anchor_stride)
        self.split = str(split)
        self.train_days = int(train_days)
        self.val_days = int(val_days)
        self.steps_per_day = int(steps_per_day)
        self.vocab = read_cell_vocab(self.data_dir)
        self.pad_cell_id = int(self.vocab["pad_cell_id"])
        self.mask_cell_id = int(self.vocab["mask_cell_id"])
        self.num_cell_tokens = int(self.vocab["num_cell_tokens"])
        self.samples: List[dict] = []
        sequences = load_run_sequences(self.data_dir, max_agents=max_agents)
        all_samples: List[dict] = []
        for seq in sequences.values():
            cells = seq["cells"]
            min_anchor = 0
            max_anchor = len(cells) - self.horizon_steps - 1
            if max_anchor <= min_anchor:
                continue
            for anchor_idx in range(min_anchor, max_anchor + 1, self.anchor_stride):
                all_samples.append(self._make_sample(seq, anchor_idx))
                if max_samples is not None and len(all_samples) >= max_samples:
                    break
            if max_samples is not None and len(all_samples) >= max_samples:
                break

        self.time_origin_step = min((int(sample["anchor_timestamp"]) for sample in all_samples), default=0)
        if split == "all":
            self.samples = all_samples
        elif split in {"train", "val", "test"}:
            self.samples = self._time_split_samples(all_samples, split)
        else:
            raise ValueError("split must be one of train, val, test, all")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        return self.samples[idx]

    def _time_split_samples(self, samples: List[dict], split: str) -> List[dict]:
        if not samples:
            return []
        train_end = self.train_days * self.steps_per_day
        val_end = (self.train_days + self.val_days) * self.steps_per_day
        selected: List[dict] = []
        for sample in samples:
            relative_step = int(sample["anchor_timestamp"]) - self.time_origin_step
            if split == "train" and relative_step < train_end:
                selected.append(sample)
            elif split == "val" and train_end <= relative_step < val_end:
                selected.append(sample)
            elif split == "test" and relative_step >= val_end:
                selected.append(sample)
        return selected

    def _make_sample(self, seq: dict, anchor_idx: int) -> dict:
        cells = seq["cells"]
        past = build_past_events_from_anchor(cells, anchor_idx, self.past_event_len)
        future = build_future_events_from_anchor(cells, anchor_idx, self.horizon_steps)
        remain = int(future["remaining_current_dwell_steps"])
        event_cells, event_durations, event_mask = pad_or_truncate_departure_events(
            future["future_departure_events"],
            self.future_event_slots,
            self.horizon_steps - remain,
            self.pad_cell_id,
        )
        past_cells, past_duration_bins = self._pad_past_events(past["past_events"])
        anchor_step = int(seq["start_step"]) + int(anchor_idx)
        timestamp = seq["timestamps"][anchor_idx] if seq["timestamps"] else ""
        return {
            "past_event_cells": torch.tensor(past_cells, dtype=torch.long),
            "past_event_duration_bins": torch.tensor(past_duration_bins, dtype=torch.long),
            "current_cell": torch.tensor(int(future["current_cell"]), dtype=torch.long),
            "elapsed_current_dwell_bin": torch.tensor(
                duration_to_bin(int(past["elapsed_current_dwell_steps"]), allow_zero=False),
                dtype=torch.long,
            ),
            "remaining_current_dwell_bin": torch.tensor(
                duration_to_bin(remain, allow_zero=True),
                dtype=torch.long,
            ),
            "remaining_current_dwell_steps": torch.tensor(remain, dtype=torch.long),
            "future_departure_event_cells": torch.tensor(event_cells, dtype=torch.long),
            "future_departure_event_duration_bins": torch.tensor(
                [duration_to_bin(d, allow_zero=False) if m else 0 for d, m in zip(event_durations, event_mask)],
                dtype=torch.long,
            ),
            "future_departure_event_durations": torch.tensor(event_durations, dtype=torch.long),
            "future_departure_event_mask": torch.tensor(event_mask, dtype=torch.bool),
            "anchor_timestamp": torch.tensor(anchor_step, dtype=torch.long),
            "agent_id": torch.tensor(int(seq["agent_id"]), dtype=torch.long),
            "window_id": torch.tensor(anchor_step, dtype=torch.long),
            "target_dense_cells": torch.tensor(
                list(cells[anchor_idx + 1 : anchor_idx + 1 + self.horizon_steps]),
                dtype=torch.long,
            ),
            "time_of_day": torch.tensor(anchor_step % 288, dtype=torch.long),
            "day_of_week": torch.tensor((anchor_step // 288) % 7, dtype=torch.long),
        }

    def _pad_past_events(self, events: Iterable[dict]) -> tuple[list[int], list[int]]:
        events = list(events)[-self.past_event_len :]
        pad_n = self.past_event_len - len(events)
        cells = [self.pad_cell_id] * pad_n + [int(e["cell_id"]) for e in events]
        duration_bins = [0] * pad_n + [
            duration_to_bin(int(e["dwell_steps"]), allow_zero=False) for e in events
        ]
        return cells, duration_bins


def dataset_diagnostics(dataset: EventTrajectoryDataset) -> dict:
    if not dataset.samples:
        return {}
    dwell_values = []
    move_windows = 0
    for sample in dataset.samples:
        dwell_values.extend(
            int(v) for v, m in zip(
                sample["future_departure_event_durations"].tolist(),
                sample["future_departure_event_mask"].tolist(),
            )
            if m
        )
        if bool(sample["future_departure_event_mask"].any()):
            move_windows += 1
    dwell_values = dwell_values or [0]
    sorted_dwell = sorted(dwell_values)
    anchors = [int(sample["anchor_timestamp"]) for sample in dataset.samples]
    min_anchor = min(anchors)
    max_anchor = max(anchors)
    return {
        "num_samples": len(dataset.samples),
        "num_cell_tokens": dataset.num_cell_tokens,
        "split": dataset.split,
        "min_anchor_step": min_anchor,
        "max_anchor_step": max_anchor,
        "min_relative_day": (min_anchor - dataset.time_origin_step) // max(1, dataset.steps_per_day),
        "max_relative_day": (max_anchor - dataset.time_origin_step) // max(1, dataset.steps_per_day),
        "mean_departure_event_dwell": sum(dwell_values) / len(dwell_values),
        "median_departure_event_dwell": sorted_dwell[len(sorted_dwell) // 2],
        "move_window_ratio": move_windows / len(dataset.samples),
    }
