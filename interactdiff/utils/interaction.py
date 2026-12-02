from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from typing import Callable, Dict, Iterable, List

from interactdiff.utils.cell_geometry import get_quadtree_parent, same_quadtree_parent


def interval_overlap(a: dict, b: dict) -> tuple[int, int, int]:
    start = max(int(a["start_step"]), int(b["start_step"]))
    end = min(int(a["end_step"]), int(b["end_step"]))
    duration = max(0, end - start + 1)
    return start, end, duration


def construct_interactions(
    intervals_by_agent: Dict[int, Iterable[dict]],
    min_overlap_steps: int = 1,
    weak_neighbor_fn: Callable[[int, int], bool] | None = None,
    weak_parent_levels: int = 1,
    include_strong: bool = True,
    include_weak: bool = True,
) -> List[dict]:
    """Construct same-cell strong and neighboring-cell weak interactions.

    Strong interactions require temporal overlap in the same quadtree leaf cell.
    Weak interactions require temporal overlap in different quadtree leaf cells
    that share the same quadtree parent. The default minimum overlap is one
    5-minute step, matching step-level contact detection while still retaining
    start/end intervals for ordering.
    """
    if int(min_overlap_steps) <= 1:
        return _construct_step_interactions(
            intervals_by_agent,
            weak_neighbor_fn=weak_neighbor_fn,
            weak_parent_levels=weak_parent_levels,
            include_strong=include_strong,
            include_weak=include_weak,
        )

    if weak_neighbor_fn is None:
        weak_neighbor_fn = lambda a, b: same_quadtree_parent(a, b, levels=weak_parent_levels)
    interactions: List[dict] = []
    agents = sorted(int(a) for a in intervals_by_agent)
    for agent_u, agent_v in combinations(agents, 2):
        for interval_u in intervals_by_agent[agent_u]:
            for interval_v in intervals_by_agent[agent_v]:
                start, end, duration = interval_overlap(interval_u, interval_v)
                if duration < min_overlap_steps:
                    continue
                cell_u = int(interval_u["cell_id"])
                cell_v = int(interval_v["cell_id"])
                if cell_u == cell_v:
                    if not include_strong:
                        continue
                    interaction_type = "strong"
                else:
                    if not include_weak:
                        continue
                    if not weak_neighbor_fn(cell_u, cell_v):
                        continue
                    interaction_type = "weak"
                if interaction_type:
                    interactions.append(
                        {
                            "agent_u": min(agent_u, agent_v),
                            "agent_v": max(agent_u, agent_v),
                            "start_step": start,
                            "end_step": end,
                            "duration_steps": duration,
                            "interaction_type": interaction_type,
                            "cell_u": cell_u,
                            "cell_v": cell_v,
                            "neighbor_rule": "same_cell"
                            if interaction_type == "strong"
                            else f"same_quadtree_parent_{weak_parent_levels}",
                        }
                    )
    return sort_interaction_order(interactions)


def _construct_step_interactions(
    intervals_by_agent: Dict[int, Iterable[dict]],
    weak_neighbor_fn: Callable[[int, int], bool] | None = None,
    weak_parent_levels: int = 1,
    include_strong: bool = True,
    include_weak: bool = True,
) -> List[dict]:
    """Construct one-step-minimum interactions by grouping occupied cells.

    The evaluator's default minimum overlap is one 5-minute step. In that case
    it is much cheaper to group agents by occupied cell at each step than to
    compare every pair of agents in a window.
    """
    occupied_by_step: dict[int, dict[int, set[int]]] = defaultdict(lambda: defaultdict(set))
    for agent_id, intervals in intervals_by_agent.items():
        agent = int(agent_id)
        for interval in intervals:
            cell = int(interval["cell_id"])
            for step in range(int(interval["start_step"]), int(interval["end_step"]) + 1):
                occupied_by_step[step][cell].add(agent)

    edge_steps: dict[tuple[int, int, str, int, int], list[int]] = defaultdict(list)
    for step, cell_to_agents in occupied_by_step.items():
        if include_strong:
            for cell, agents in cell_to_agents.items():
                sorted_agents = sorted(agents)
                for agent_u, agent_v in combinations(sorted_agents, 2):
                    edge_steps[(agent_u, agent_v, "strong", int(cell), int(cell))].append(step)

        if not include_weak:
            continue

        if weak_neighbor_fn is None:
            parent_to_cells: dict[str, list[int]] = defaultdict(list)
            for cell in cell_to_agents:
                parent = get_quadtree_parent(cell, levels=weak_parent_levels)
                if parent is not None:
                    parent_to_cells[parent].append(int(cell))
            candidate_cell_pairs = (
                pair
                for cells in parent_to_cells.values()
                for pair in combinations(sorted(cells), 2)
            )
        else:
            cells = sorted(int(cell) for cell in cell_to_agents)
            candidate_cell_pairs = (
                (cell_u, cell_v)
                for cell_u, cell_v in combinations(cells, 2)
                if weak_neighbor_fn(cell_u, cell_v)
            )

        for cell_a, cell_b in candidate_cell_pairs:
            for agent_a in cell_to_agents[cell_a]:
                for agent_b in cell_to_agents[cell_b]:
                    if agent_a == agent_b:
                        continue
                    if agent_a < agent_b:
                        edge = (agent_a, agent_b, "weak", cell_a, cell_b)
                    else:
                        edge = (agent_b, agent_a, "weak", cell_b, cell_a)
                    edge_steps[edge].append(step)

    interactions: List[dict] = []
    for (agent_u, agent_v, interaction_type, cell_u, cell_v), steps in edge_steps.items():
        for start, end in _merge_steps(sorted(set(steps))):
            interactions.append(
                {
                    "agent_u": agent_u,
                    "agent_v": agent_v,
                    "start_step": start,
                    "end_step": end,
                    "duration_steps": end - start + 1,
                    "interaction_type": interaction_type,
                    "cell_u": cell_u,
                    "cell_v": cell_v,
                    "neighbor_rule": "same_cell"
                    if interaction_type == "strong"
                    else f"same_quadtree_parent_{weak_parent_levels}",
                }
            )
    return sort_interaction_order(interactions)


def _merge_steps(steps: list[int]) -> list[tuple[int, int]]:
    if not steps:
        return []
    ranges = []
    start = prev = int(steps[0])
    for step in steps[1:]:
        step = int(step)
        if step == prev + 1:
            prev = step
            continue
        ranges.append((start, prev))
        start = prev = step
    ranges.append((start, prev))
    return ranges


def interaction_identity(event: dict, include_type: bool = True, include_cells: bool = True) -> tuple:
    u, v = int(event['agent_u']), int(event['agent_v'])
    cu, cv = int(event.get('cell_u', -1)), int(event.get('cell_v', -1))
    if u > v:
        u, v, cu, cv = v, u, cv, cu
    key = (u, v)
    if include_type:
        key += (str(event.get('interaction_type', '')),)
    if include_cells:
        key += (cu, cv)
    return key


def sort_interaction_order(events: Iterable[dict]) -> List[dict]:
    return sorted(
        events,
        key=lambda e: (
            int(e["start_step"]),
            -int(e["duration_steps"]),
            *interaction_identity(e),
        ),
    )
