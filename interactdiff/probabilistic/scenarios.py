from __future__ import annotations

import numpy as np

from interactdiff.utils.event_expand import events_to_intervals
from interactdiff.utils.interaction import construct_interactions


def sampled_scenarios(paths_by_agent, num_scenarios, seed):
    if num_scenarios < 1: raise ValueError("num_scenarios must be positive")
    rng = np.random.default_rng(seed)
    distributions = []
    for agent in sorted(paths_by_agent):
        paths = paths_by_agent[agent]
        weights = np.asarray([path.weight for path in paths])
        if not np.isfinite(weights).all() or np.any(weights < 0) or not np.isclose(weights.sum(), 1):
            raise ValueError("Invalid path weights")
        distributions.append((agent, paths, weights))
    for _ in range(num_scenarios):
        scenario = {}
        for agent, paths, weights in distributions:
            scenario[agent] = paths[int(rng.choice(len(paths), p=weights))].dense_trajectory
        yield scenario, 1.0 / num_scenarios  # Never multiply by selected-path weights again.


def interactions_from_scenario(scenario, start_step, min_overlap_steps=1, weak_parent_levels=1):
    intervals = {agent: events_to_intervals(agent, start_step, dense.tolist()) for agent,dense in scenario.items()}
    return construct_interactions(intervals, min_overlap_steps=min_overlap_steps, weak_parent_levels=weak_parent_levels)


def order_probability_blocks(ranks, block_size=64):
    """All supported pairs, vectorized in bounded memory; i<j fixes label orientation."""
    n = ranks.shape[1]
    for begin in range(0, n, block_size):
        stop = min(n, begin + block_size)
        a, b = ranks[:, begin:stop, None], ranks[:, None, :]
        both = (a >= 0) & (b >= 0)
        support = both.sum(axis=0)
        ab = ((a < b) & both).sum(axis=0)
        rows, cols = np.nonzero((support > 0) & (np.arange(begin, stop)[:,None] < np.arange(n)[None,:]))
        yield rows + begin, cols, support[rows,cols], ab[rows,cols] / support[rows,cols]
