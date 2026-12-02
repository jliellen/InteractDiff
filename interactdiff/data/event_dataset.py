from __future__ import annotations

import csv
import gzip
import json
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import torch
from torch.utils.data import Dataset

from interactdiff.utils.agent_split import deterministic_agent_partition, normalize_agent_split_metadata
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


class LazyEventSamples(Sequence):
    def __init__(self, make_sample, anchors):
        self.make_sample = make_sample
        self.anchors = anchors

    def __len__(self):
        return len(self.anchors)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self.make_sample(seq, anchor) for seq, anchor in self.anchors[index]]
        return self.make_sample(*self.anchors[index])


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
        heldout_agent_ratio: float = 0.0,
        agent_split_seed: int = 42,
        test_agent_partition: str = "heldout",
        validation_agent_partition: str = "non_heldout",
        lazy_samples: bool = False,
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
        self.heldout_agent_ratio = float(heldout_agent_ratio)
        self.agent_split_seed = int(agent_split_seed)
        self.test_agent_partition = str(test_agent_partition)
        self.validation_agent_partition = str(validation_agent_partition)
        if self.validation_agent_partition not in {"non_heldout", "heldout"}:
            raise ValueError("validation_agent_partition must be non_heldout or heldout")
        if self.split == "val" and self.validation_agent_partition == "heldout" and not 0 < self.heldout_agent_ratio < 1:
            raise ValueError("Validation with heldout agents requires a positive heldout ratio")
        if self.test_agent_partition not in {"non_heldout", "heldout", "all"}:
            raise ValueError("test_agent_partition must be one of non_heldout, heldout, all")
        self.vocab = read_cell_vocab(self.data_dir)
        self.pad_cell_id = int(self.vocab["pad_cell_id"])
        self.mask_cell_id = int(self.vocab["mask_cell_id"])
        self.num_cell_tokens = int(self.vocab["num_cell_tokens"])
        self.samples: List[dict] = []
        protocol_path = self.data_dir / "real_data_protocol.json"
        self.real_data_protocol = (
            normalize_agent_split_metadata(json.loads(protocol_path.read_text()))
            if protocol_path.exists() else {}
        )
        if self.real_data_protocol.get('window_storage') == 'grid':
            from interactdiff.data.real_grid import RealGridSamples
            self.steps_per_day = int(self.real_data_protocol['steps_per_day'])
            self.time_origin_step = int(self.real_data_protocol['time_origin_step'])
            self.non_heldout_agent_ids = set(map(int,self.real_data_protocol['non_heldout_agent_ids']))
            self.heldout_agent_ids = set(map(int,self.real_data_protocol['heldout_agent_ids']))
            if self.non_heldout_agent_ids & self.heldout_agent_ids:raise ValueError('Real-data identity cohorts overlap')
            self.samples = RealGridSamples(self,max_agents,max_samples)
            return
        sequences = load_run_sequences(self.data_dir)
        self.time_origin_step = int(self.real_data_protocol.get("time_origin_step",
            min((seq["start_step"] for seq in sequences.values()), default=0)))
        self.non_heldout_agent_ids, self.heldout_agent_ids = deterministic_agent_partition(
            (seq["agent_id"] for seq in sequences.values()),
            heldout_ratio=self.heldout_agent_ratio,
            seed=self.agent_split_seed,
        )
        if self.real_data_protocol:
            self.non_heldout_agent_ids = set(map(int, self.real_data_protocol["non_heldout_agent_ids"]))
            self.heldout_agent_ids = set(map(int, self.real_data_protocol["heldout_agent_ids"]))
            if self.non_heldout_agent_ids & self.heldout_agent_ids:
                raise ValueError("Real-data agent cohorts overlap")
        if self.heldout_agent_ids:
            eligible_agent_ids = self.non_heldout_agent_ids
            if self.split == "test" and self.test_agent_partition == "heldout":
                eligible_agent_ids = self.heldout_agent_ids
            elif self.split == "val" and self.validation_agent_partition == "heldout":
                eligible_agent_ids = self.heldout_agent_ids
            elif self.split in {"test", "all"} and self.test_agent_partition == "all":
                eligible_agent_ids = self.non_heldout_agent_ids | self.heldout_agent_ids
            elif self.split == "all":
                eligible_agent_ids = self.non_heldout_agent_ids | self.heldout_agent_ids
            sequences = {
                trajectory_id: seq
                for trajectory_id, seq in sequences.items()
                if int(seq["agent_id"]) in eligible_agent_ids
            }
        if max_agents is not None:
            sequences = dict(list(sequences.items())[:max_agents])
        if split not in {"train", "val", "test", "all"}:
            raise ValueError("split must be one of train, val, test, all")
        all_samples = []
        for seq in sequences.values():
            cells = seq["cells"]
            # Cache the identical historical event representation once per agent.
            # Re-scanning the full history for every anchor is quadratic in days.
            starts = [i for i, cell in enumerate(cells) if i == 0 or cell != cells[i - 1]]
            seq["event_starts"] = starts
            seq["history_events"] = [
                {"cell_id": cells[start], "dwell_steps": end - start}
                for start, end in zip(starts, starts[1:] + [len(cells)])
            ]
            min_anchor = 0
            if self.real_data_protocol.get("global_anchor_alignment"):
                min_anchor = (self.time_origin_step - seq["start_step"]) % self.anchor_stride
            max_anchor = len(cells) - self.horizon_steps - 1
            if max_anchor < min_anchor:
                continue
            for anchor_idx in range(min_anchor, max_anchor + 1, self.anchor_stride):
                relative_step = seq["start_step"] + anchor_idx - self.time_origin_step
                if not self._anchor_in_split(relative_step, split):
                    continue
                all_samples.append((seq, anchor_idx) if lazy_samples else self._make_sample(seq, anchor_idx))
                if max_samples is not None and len(all_samples) >= max_samples:
                    break
            if max_samples is not None and len(all_samples) >= max_samples:
                break

        self.samples = LazyEventSamples(self._make_sample, all_samples) if lazy_samples else all_samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        return self.samples[idx]

    def _time_split_samples(self, samples: List[dict], split: str) -> List[dict]:
        return [sample for sample in samples if self._anchor_in_split(
            int(sample["anchor_timestamp"]) - self.time_origin_step, split
        )]

    def _anchor_in_split(self, relative_step: int, split: str) -> bool:
        train_end = self.train_days * self.steps_per_day
        val_end = (self.train_days + self.val_days) * self.steps_per_day
        target_end = relative_step + self.horizon_steps
        if split == "train":
            return 0 <= relative_step and target_end < train_end
        if split == "val":
            return train_end <= relative_step and target_end < val_end
        if split == "test":
            return relative_step >= val_end
        return split == "all"

    def _make_sample(self, seq: dict, anchor_idx: int) -> dict:
        cells = seq["cells"]
        if "event_starts" in seq:
            event_idx = bisect_right(seq["event_starts"], anchor_idx) - 1
            past = {
                "elapsed_current_dwell_steps": anchor_idx - seq["event_starts"][event_idx] + 1,
                "past_events": seq["history_events"][max(0, event_idx - self.past_event_len):event_idx],
            }
        else:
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
        protocol = getattr(self, 'real_data_protocol', {})
        # Keep the original model's 288 calendar-time embeddings. A minute-grid
        # index is converted to a five-minute time-of-day bin, never modulo 288.
        if protocol.get('step_seconds'):
            relative = anchor_step-self.time_origin_step
            time_of_day = (relative*int(protocol['step_seconds'])//300) % 288
            day_of_week = (relative//self.steps_per_day+int(protocol.get('day_of_week_offset',0))) % 7
        else:
            time_of_day = anchor_step % 288
            day_of_week = (anchor_step//288+int(protocol.get('day_of_week_offset',0))) % 7
        sample = {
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
            "time_of_day": torch.tensor(time_of_day, dtype=torch.long),
            "day_of_week": torch.tensor(day_of_week, dtype=torch.long),
        }
        if getattr(self, "real_data_protocol", {}):
            events = list(past["past_events"])[-self.past_event_len:]
            sample["past_event_durations"] = torch.tensor([0] * (self.past_event_len-len(events)) +
                [int(event["dwell_steps"]) for event in events], dtype=torch.long)
            sample["elapsed_current_dwell_steps"] = torch.tensor(int(past["elapsed_current_dwell_steps"]), dtype=torch.long)
        return sample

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
    sample_agent_ids = {int(sample["agent_id"]) for sample in dataset.samples}
    min_anchor = min(anchors)
    max_anchor = max(anchors)
    return {
        "num_samples": len(dataset.samples),
        "num_cell_tokens": dataset.num_cell_tokens,
        "num_agents": len(sample_agent_ids),
        "agent_partition": (dataset.test_agent_partition if dataset.split == "test" else
                            dataset.validation_agent_partition if dataset.split == "val" else "non_heldout"),
        "heldout_agent_ratio": dataset.heldout_agent_ratio,
        "agent_split_seed": dataset.agent_split_seed,
        "num_non_heldout_agents_total": len(dataset.non_heldout_agent_ids),
        "num_heldout_agents_total": len(dataset.heldout_agent_ids),
        "split": dataset.split,
        "min_anchor_step": min_anchor,
        "max_anchor_step": max_anchor,
        "min_relative_day": (min_anchor - dataset.time_origin_step) // max(1, dataset.steps_per_day),
        "max_relative_day": (max_anchor - dataset.time_origin_step) // max(1, dataset.steps_per_day),
        "mean_departure_event_dwell": sum(dwell_values) / len(dwell_values),
        "median_departure_event_dwell": sorted_dwell[len(sorted_dwell) // 2],
        "move_window_ratio": move_windows / len(dataset.samples),
    }
