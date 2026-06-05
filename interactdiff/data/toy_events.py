from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import torch
from torch.utils.data import Dataset

from interactdiff.data.event_builder import (
    build_future_events_from_anchor,
    build_past_events_from_anchor,
    dense_cells_to_events,
    events_to_dense_cells,
    pad_or_truncate_departure_events,
)
from interactdiff.utils.duration_bins import duration_to_bin
from interactdiff.utils.event_expand import expand_departure_events_to_dense
from interactdiff.utils.interaction import construct_interactions


@dataclass(frozen=True)
class ToyConfig:
    horizon_steps: int = 10
    past_event_len: int = 16
    future_event_slots: int = 5
    pad_cell_id: int = 0


def make_toy_dense_sequences(repeats: int = 8) -> Dict[int, List[int]]:
    base = {
        0: [1] * 4 + [2] * 3 + [3] * 3 + [4] * 4 + [2] * 3 + [5] * 4,
        1: [6] * 4 + [2] * 3 + [3] * 3 + [7] * 4 + [2] * 3 + [8] * 4,
        2: [9] * 5 + [10] * 2 + [11] * 5 + [10] * 3 + [12] * 4,
    }
    return {agent: seq * repeats for agent, seq in base.items()}


class ToyEventDataset(Dataset):
    def __init__(self, config: ToyConfig = ToyConfig(), repeats: int = 8):
        self.config = config
        self.sequences = make_toy_dense_sequences(repeats=repeats)
        self.samples = []
        self.num_cell_tokens = 14
        self.mask_cell_id = 13
        for agent_id, cells in self.sequences.items():
            start = config.past_event_len + 1
            stop = len(cells) - config.horizon_steps - 1
            for anchor_idx in range(start, stop):
                self.samples.append(_make_sample(cells, anchor_idx, agent_id, anchor_idx, config))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        return self.samples[idx]


def _make_sample(
    cells: List[int],
    anchor_idx: int,
    agent_id: int,
    window_id: int,
    config: ToyConfig,
) -> dict:
    past = build_past_events_from_anchor(cells, anchor_idx, config.past_event_len)
    future = build_future_events_from_anchor(cells, anchor_idx, config.horizon_steps)
    remain = int(future["remaining_current_dwell_steps"])
    event_cells, event_durations, event_mask = pad_or_truncate_departure_events(
        future["future_departure_events"],
        config.future_event_slots,
        config.horizon_steps - remain,
        config.pad_cell_id,
    )

    past_events = list(past["past_events"])
    pad_n = max(0, config.past_event_len - len(past_events))
    past_cells = [config.pad_cell_id] * pad_n + [int(e["cell_id"]) for e in past_events]
    past_dur = [0] * pad_n + [
        duration_to_bin(int(e["dwell_steps"]), allow_zero=False) for e in past_events
    ]

    return {
        "past_event_cells": torch.tensor(past_cells, dtype=torch.long),
        "past_event_duration_bins": torch.tensor(past_dur, dtype=torch.long),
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
        "anchor_timestamp": torch.tensor(anchor_idx, dtype=torch.long),
        "agent_id": torch.tensor(agent_id, dtype=torch.long),
        "window_id": torch.tensor(window_id, dtype=torch.long),
        "target_dense_cells": torch.tensor(
            list(cells[anchor_idx + 1 : anchor_idx + 1 + config.horizon_steps]),
            dtype=torch.long,
        ),
        "time_of_day": torch.tensor(anchor_idx % 288, dtype=torch.long),
        "day_of_week": torch.tensor((anchor_idx // 288) % 7, dtype=torch.long),
    }


def run_checks() -> None:
    dense = [1, 1, 1, 1, 2, 2, 3]
    events = dense_cells_to_events(dense)
    assert [(e["cell_id"], e["dwell_steps"]) for e in events] == [(1, 4), (2, 2), (3, 1)]
    assert events_to_dense_cells(events, horizon=7) == dense

    seq = [1, 1, 1, 1, 1, 2, 2, 2, 3, 3]
    future = build_future_events_from_anchor(seq, anchor_idx=2, horizon=7)
    assert future["remaining_current_dwell_steps"] == 2
    assert [(e["cell_id"], e["dwell_steps"]) for e in future["future_departure_events"]] == [
        (2, 3),
        (3, 2),
    ]
    expanded = expand_departure_events_to_dense(
        future["current_cell"],
        future["remaining_current_dwell_steps"],
        future["future_departure_events"],
        horizon=7,
    )
    assert expanded == seq[3:10]

    intervals = {
        0: [{"agent_id": 0, "cell_id": 2, "start_step": 0, "end_step": 6, "dwell_steps": 7}],
        1: [{"agent_id": 1, "cell_id": 2, "start_step": 2, "end_step": 8, "dwell_steps": 7}],
    }
    interactions = construct_interactions(
        intervals,
        weak_neighbor_fn=lambda a, b: True,
        min_overlap_steps=3,
    )
    assert len(interactions) == 1
    assert ToyEventDataset()[0]["target_dense_cells"].numel() == ToyConfig().horizon_steps


if __name__ == "__main__":
    run_checks()
    print("toy checks passed")
