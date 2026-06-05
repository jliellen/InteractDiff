from __future__ import annotations

from typing import Dict, Iterable, List, Sequence

from interactdiff.data.event_builder import dense_cells_to_events, build_future_events_from_anchor


def merge_consecutive_events(events: Iterable[dict | tuple[int, int]]) -> List[dict]:
    merged: List[dict] = []
    for event in events:
        if isinstance(event, dict):
            cell_id = int(event["cell_id"])
            dwell_steps = int(event["dwell_steps"])
        else:
            cell_id, dwell_steps = event
            cell_id = int(cell_id)
            dwell_steps = int(dwell_steps)
        if dwell_steps <= 0:
            continue
        if merged and merged[-1]["cell_id"] == cell_id:
            merged[-1]["dwell_steps"] += dwell_steps
        else:
            merged.append({"cell_id": cell_id, "dwell_steps": dwell_steps})
    return merged


def expand_departure_events_to_dense(
    current_cell: int,
    remaining_current_dwell_steps: int,
    departure_events: Sequence[dict | tuple[int, int]],
    horizon: int,
) -> List[int]:
    dense: List[int] = []
    remain = max(0, int(remaining_current_dwell_steps))
    dense.extend([int(current_cell)] * min(remain, int(horizon)))
    for event in merge_consecutive_events(departure_events):
        dense.extend([int(event["cell_id"])] * int(event["dwell_steps"]))
        if len(dense) >= horizon:
            return dense[:horizon]
    if len(dense) < horizon:
        fill = dense[-1] if dense else int(current_cell)
        dense.extend([fill] * (horizon - len(dense)))
    return dense[:horizon]


def dense_future_to_departure_events(
    cells: Sequence[int],
    anchor_idx: int,
    horizon: int,
) -> Dict[str, object]:
    return build_future_events_from_anchor(cells, anchor_idx, horizon)


def events_to_intervals(
    agent_id: int,
    start_step: int,
    dense_cells: Sequence[int],
) -> List[dict]:
    events = dense_cells_to_events(dense_cells)
    intervals: List[dict] = []
    for event in events:
        intervals.append(
            {
                "agent_id": agent_id,
                "cell_id": int(event["cell_id"]),
                "start_step": int(start_step) + int(event["start_step"]),
                "end_step": int(start_step) + int(event["end_step"]),
                "dwell_steps": int(event["dwell_steps"]),
            }
        )
    return intervals

