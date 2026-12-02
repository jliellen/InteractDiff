"""Window-local location-aware scores for sampled mobility forecasts."""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256

import numpy as np

from interactdiff.evaluation.interactions import edge_set
from interactdiff.probabilistic.scenarios import order_probability_blocks
from interactdiff.utils.interaction import interaction_identity, sort_interaction_order
from interactdiff.utils.metrics import match_episode_groups

PROTOCOL = "location_step_overlap_order_v1"
RELATIONS = ("strong", "weak")


def group_episodes(events):
    groups = defaultdict(list)
    for rank, event in enumerate(events):
        groups[interaction_identity(event)].append((rank, event))
    return groups


class WindowScenarioMetrics:
    def __init__(self, truth, scenario_count):
        if scenario_count < 1:
            raise ValueError("At least one scenario is required")
        self.scenario_count = scenario_count
        self.observed = 0
        self.truth = {kind: sort_interaction_order(e for e in truth if e["interaction_type"] == kind)
                      for kind in RELATIONS}
        self.truth_steps = {kind: edge_set(self.truth[kind]) for kind in RELATIONS}
        self.truth_groups = {kind: group_episodes(self.truth[kind]) for kind in RELATIONS}
        self.predicted_steps = {kind: Counter() for kind in RELATIONS}
        self.ranks = {kind: np.full((scenario_count, len(self.truth[kind])), -1, dtype=np.int32)
                      for kind in RELATIONS}

    def observe(self, events):
        if self.observed >= self.scenario_count:
            raise ValueError("Too many scenarios for this window")
        for kind in RELATIONS:
            # The interaction constructor returns events in deterministic
            # start/duration/identity order. Filtering preserves that order.
            predicted = [e for e in events if e["interaction_type"] == kind]
            self.predicted_steps[kind].update(edge_set(predicted))
            matched = match_episode_groups(group_episodes(predicted), self.truth_groups[kind],
                                           maximize_overlap=True)
            for predicted_rank, true_rank in matched:
                self.ranks[kind][self.observed, true_rank] = predicted_rank
        self.observed += 1

    def totals(self, candidate_universe=None):
        if self.observed != self.scenario_count:
            raise ValueError("Incomplete scenario draws for this window")
        result = {}
        for kind in RELATIONS:
            truth, counts = self.truth_steps[kind], self.predicted_steps[kind]
            covered = sum(key in counts for key in truth)
            # Accumulate integer squared errors before dividing by R².
            r = self.scenario_count
            squared = sum((n-r if key in truth else n)**2 for key, n in counts.items())
            squared += (len(truth)-covered)*r*r
            candidates = len(truth)+len(counts)-covered
            if candidate_universe is not None:
                universe = candidate_universe[kind]
                if not truth.issubset(universe) or not counts.keys() <= universe:
                    raise ValueError("Common universe must include truth and all generated steps")
                candidates = len(universe)

            ranks = self.ranks[kind]
            eligible = np.flatnonzero(np.any(ranks >= 0, axis=0))
            episodes = self.truth[kind]

            def fixed_id(index):
                e = episodes[index]
                key = (*interaction_identity(e), e["start_step"], e["end_step"])
                return sha256(repr(key).encode()).digest(), key

            # Hashing complete episode identities fixes the orientation
            # independently of which episode starts first.
            oriented = np.asarray(sorted(eligible, key=fixed_id), dtype=np.intp)
            supported = 0
            order_squared = 0.0
            for a, b, _, probability in order_probability_blocks(ranks[:, oriented]):
                supported += len(a)
                label = oriented[a] < oriented[b]
                order_squared += float(np.square(probability-label).sum())
            n = len(episodes)
            result[kind] = dict(gt_steps=len(truth), covered_gt_steps=covered,
                occurrence_candidates=candidates, occurrence_squared_error=squared/(r*r),
                gt_order_pairs=n*(n-1)//2, supported_gt_order_pairs=supported,
                order_squared_error=order_squared)
        return result


def aggregate_windows(windows):
    totals = {kind: Counter() for kind in RELATIONS}
    for window in windows:
        for kind in RELATIONS:
            totals[kind].update(window[kind])

    def rate(total, count):
        return total/count if count else None

    return {kind: dict(count, int_cov_at_r=rate(count["covered_gt_steps"], count["gt_steps"]),
        brier_int=rate(count["occurrence_squared_error"], count["occurrence_candidates"]),
        order_cov=rate(count["supported_gt_order_pairs"], count["gt_order_pairs"]),
        brier_ord=rate(count["order_squared_error"], count["supported_gt_order_pairs"]))
        for kind, count in totals.items()}
