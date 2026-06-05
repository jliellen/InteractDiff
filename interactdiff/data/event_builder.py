from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence


Event = Dict[str, Any]


def dense_cells_to_events(
    cells: Sequence[int],
    timestamps: Optional[Sequence[Any]] = None,
    activity_types: Optional[Sequence[Any]] = None,
) -> List[Event]:
    if not cells:
        return []
    events: List[Event] = []
    start = 0
    current = int(cells[0])
    current_activity = activity_types[0] if activity_types is not None else None
    for idx in range(1, len(cells)):
        activity_changed = (
            activity_types is not None and activity_types[idx] != current_activity
        )
        if int(cells[idx]) != current or activity_changed:
            event: Event = {
                "cell_id": current,
                "dwell_steps": idx - start,
                "start_step": start,
                "end_step": idx - 1,
            }
            if timestamps is not None:
                event["start_time"] = timestamps[start]
                event["end_time"] = timestamps[idx - 1]
            if activity_types is not None:
                event["activity_type"] = current_activity
            events.append(event)
            start = idx
            current = int(cells[idx])
            current_activity = activity_types[idx] if activity_types is not None else None
    event = {
        "cell_id": current,
        "dwell_steps": len(cells) - start,
        "start_step": start,
        "end_step": len(cells) - 1,
    }
    if timestamps is not None:
        event["start_time"] = timestamps[start]
        event["end_time"] = timestamps[-1]
    if activity_types is not None:
        event["activity_type"] = current_activity
    events.append(event)
    return events


def events_to_dense_cells(events: Iterable[Event | tuple[int, int]], horizon: Optional[int] = None) -> List[int]:
    cells: List[int] = []
    for event in events:
        if isinstance(event, dict):
            cell_id = int(event["cell_id"])
            dwell_steps = int(event["dwell_steps"])
        else:
            cell_id, dwell_steps = event
            cell_id = int(cell_id)
            dwell_steps = int(dwell_steps)
        if dwell_steps > 0:
            cells.extend([cell_id] * dwell_steps)
        if horizon is not None and len(cells) >= horizon:
            return cells[:horizon]
    if horizon is not None:
        return cells[:horizon]
    return cells


def build_future_events_from_anchor(
    cells: Sequence[int],
    anchor_idx: int,
    horizon: int,
) -> Dict[str, Any]:
    if anchor_idx < 0 or anchor_idx >= len(cells):
        raise IndexError(f"anchor_idx {anchor_idx} out of bounds for {len(cells)} cells")
    if anchor_idx + horizon >= len(cells):
        raise ValueError("cells must contain horizon future steps after anchor_idx")

    current_cell = int(cells[anchor_idx])
    remaining = 0
    future_start = anchor_idx + 1
    while (
        future_start + remaining < len(cells)
        and remaining < horizon
        and int(cells[future_start + remaining]) == current_cell
    ):
        remaining += 1

    if remaining >= horizon:
        departure_events: List[Event] = []
    else:
        departure_cells = list(cells[future_start + remaining : anchor_idx + horizon + 1])
        departure_events = dense_cells_to_events(departure_cells)
        for event in departure_events:
            event["start_step"] += future_start + remaining
            event["end_step"] += future_start + remaining

    return {
        "current_cell": current_cell,
        "remaining_current_dwell_steps": min(remaining, horizon),
        "future_departure_events": departure_events,
    }


def build_past_events_from_anchor(
    cells: Sequence[int],
    anchor_idx: int,
    past_event_len: int,
) -> Dict[str, Any]:
    if anchor_idx < 0 or anchor_idx >= len(cells):
        raise IndexError(f"anchor_idx {anchor_idx} out of bounds for {len(cells)} cells")
    current_cell = int(cells[anchor_idx])
    elapsed = 0
    pos = anchor_idx
    while pos >= 0 and int(cells[pos]) == current_cell:
        elapsed += 1
        pos -= 1
    past_dense = list(cells[: pos + 1])
    past_events = dense_cells_to_events(past_dense)
    return {
        "past_events": past_events[-past_event_len:],
        "elapsed_current_dwell_steps": elapsed,
    }


def pad_or_truncate_departure_events(
    events: Sequence[Event],
    future_event_slots: int,
    horizon_after_remaining: int,
    pad_cell_id: int,
) -> tuple[list[int], list[int], list[bool]]:
    clipped: List[Event] = []
    covered = 0
    for event in events:
        if covered >= horizon_after_remaining:
            break
        dwell = min(int(event["dwell_steps"]), horizon_after_remaining - covered)
        if dwell > 0:
            clipped.append({"cell_id": int(event["cell_id"]), "dwell_steps": dwell})
            covered += dwell

    if len(clipped) > future_event_slots:
        keep = clipped[: future_event_slots - 1]
        tail = clipped[future_event_slots - 1 :]
        tail_dwell = sum(int(e["dwell_steps"]) for e in tail)
        keep.append({"cell_id": int(tail[0]["cell_id"]), "dwell_steps": tail_dwell})
        clipped = keep

    cells = [int(e["cell_id"]) for e in clipped]
    durations = [int(e["dwell_steps"]) for e in clipped]
    mask = [True] * len(clipped)
    while len(cells) < future_event_slots:
        cells.append(int(pad_cell_id))
        durations.append(0)
        mask.append(False)
    return cells, durations, mask

