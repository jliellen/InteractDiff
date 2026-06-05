from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, Set


def build_transition_graph(events: Iterable[dict]) -> Dict[int, Set[int]]:
    graph: Dict[int, Set[int]] = defaultdict(set)
    by_agent: dict[int, list[dict]] = defaultdict(list)
    for event in events:
        agent_id = int(event.get("agent_id", event.get("trajectory_id", 0)))
        by_agent[agent_id].append(event)
    for agent_events in by_agent.values():
        agent_events.sort(key=lambda e: int(e.get("start_step", 0)))
        for prev, nxt in zip(agent_events, agent_events[1:]):
            prev_cell = int(prev["cell_id"])
            next_cell = int(nxt["cell_id"])
            if prev_cell != next_cell:
                graph[prev_cell].add(next_cell)
    return dict(graph)


def build_spatial_neighbor_graph(cell_metadata: dict, k: int = 8, radius: float | None = None) -> Dict[int, Set[int]]:
    cells = [
        (int(cell_id), float(meta["centroid_x"]), float(meta["centroid_y"]))
        for cell_id, meta in cell_metadata.items()
        if "centroid_x" in meta and "centroid_y" in meta
    ]
    graph: Dict[int, Set[int]] = defaultdict(set)
    for cell_id, x, y in cells:
        distances = []
        for other_id, ox, oy in cells:
            if other_id == cell_id:
                continue
            dist = ((x - ox) ** 2 + (y - oy) ** 2) ** 0.5
            if radius is None or dist <= radius:
                distances.append((dist, other_id))
        distances.sort()
        for _, other_id in distances[:k]:
            graph[cell_id].add(other_id)
    return dict(graph)

