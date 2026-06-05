from __future__ import annotations

from typing import Dict, Iterable, Set


class EventCandidateProvider:
    def __init__(
        self,
        transition_graph: Dict[int, Iterable[int]] | None = None,
        spatial_graph: Dict[int, Iterable[int]] | None = None,
        include_self: bool = False,
    ):
        self.transition_graph = {int(k): {int(v) for v in vals} for k, vals in (transition_graph or {}).items()}
        self.spatial_graph = {int(k): {int(v) for v in vals} for k, vals in (spatial_graph or {}).items()}
        self.include_self = bool(include_self)

    def get_event_candidate_cells(self, previous_cell: int) -> Set[int]:
        previous_cell = int(previous_cell)
        candidates = set(self.transition_graph.get(previous_cell, set()))
        candidates.update(self.spatial_graph.get(previous_cell, set()))
        if self.include_self:
            candidates.add(previous_cell)
        return candidates

    def ensure_gt_in_candidates(self, candidates: Iterable[int], gt_cell: int) -> tuple[Set[int], bool]:
        out = {int(c) for c in candidates}
        gt_cell = int(gt_cell)
        was_missing = gt_cell not in out
        out.add(gt_cell)
        return out, was_missing


def get_event_candidate_cells(previous_cell: int, provider: EventCandidateProvider | None = None) -> Set[int]:
    if provider is None:
        return set()
    return provider.get_event_candidate_cells(previous_cell)


def ensure_gt_in_candidates(candidates: Iterable[int], gt_cell: int) -> tuple[Set[int], bool]:
    out = {int(c) for c in candidates}
    gt_cell = int(gt_cell)
    missing = gt_cell not in out
    out.add(gt_cell)
    return out, missing

