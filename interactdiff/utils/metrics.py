from __future__ import annotations

from collections import defaultdict
from typing import Sequence

import torch

from interactdiff.utils.interaction import interaction_identity, interval_overlap, sort_interaction_order


def dense_accuracy_at_k(pred: torch.Tensor, target: torch.Tensor, k: int) -> float:
    k = min(int(k), pred.shape[-1], target.shape[-1])
    if k <= 0:
        return 0.0
    return float((pred[..., :k] == target[..., :k]).float().mean().detach().cpu())


def dense_mean_accuracy(pred: torch.Tensor, target: torch.Tensor) -> float:
    k = min(pred.shape[-1], target.shape[-1])
    if k <= 0:
        return 0.0
    return float((pred[..., :k] == target[..., :k]).float().mean().detach().cpu())


def dense_exact_sequence_accuracy(pred: torch.Tensor, target: torch.Tensor, horizon: int | None = None) -> float:
    k = min(pred.shape[-1], target.shape[-1])
    if horizon is not None:
        k = min(k, int(horizon))
    if k <= 0:
        return 0.0
    return float((pred[..., :k] == target[..., :k]).all(dim=-1).float().mean().detach().cpu())


def dwell_duration_mae(pred: torch.Tensor, target: torch.Tensor) -> float:
    if pred.numel() == 0:
        return 0.0
    return float((pred.float() - target.float()).abs().mean().detach().cpu())


def interaction_location_key(
    event: dict,
    include_type: bool = True,
    include_cells: bool = True,
) -> tuple:
    return interaction_identity(event, include_type, include_cells)


def _match_intervals(predicted, truth, *, maximize_overlap=False):
    """Match same-identity runs by the requested lexicographic objective."""
    n, m = len(predicted), len(truth)
    if n == m == 1:
        return [(0, 0)] if interval_overlap(predicted[0], truth[0])[2] else []
    # Same-identity episodes are disjoint within each list, so overlapping
    # matches cannot cross. Compare suffixes and recover a monotone assignment.
    best = [[(0, 0)] * (m + 1) for _ in range(n + 1)]
    overlaps = [[interval_overlap(p, g)[2] for g in truth] for p in predicted]
    def with_match(tail, overlap):
        first, second = (overlap, 1) if maximize_overlap else (1, overlap)
        return tail[0]+first, tail[1]+second

    for i in reversed(range(n)):
        for j in reversed(range(m)):
            best[i][j] = max(best[i+1][j], best[i][j+1])
            if overlaps[i][j]:
                best[i][j] = max(best[i][j], with_match(best[i+1][j+1], overlaps[i][j]))

    matches = []
    i = j = 0
    while i < n and j < m:
        if overlaps[i][j] and best[i][j] == with_match(best[i+1][j+1], overlaps[i][j]):
            matches.append((i, j))
            i += 1
            j += 1
        elif best[i][j] == best[i][j+1]:
            j += 1
        else:
            i += 1
    return matches


def matched_episode_order(predicted, truth, include_cells=True, include_type=True):
    """Return true positions in predicted order for time-overlapping episode matches."""
    def grouped(events):
        groups = defaultdict(list)
        for position, event in enumerate(sort_interaction_order(events)):
            key = interaction_identity(event, include_type=include_type, include_cells=include_cells)
            groups[key].append((position, event))
        return groups

    predicted_groups, true_groups = grouped(predicted), grouped(truth)
    return [true_position for _, true_position in sorted(match_episode_groups(predicted_groups, true_groups))]


def match_episode_groups(predicted_groups, true_groups, *, maximize_overlap=False):
    """Yield predicted and true ranks matched by identity and positive overlap."""
    for key in predicted_groups.keys() & true_groups.keys():
        p, g = predicted_groups[key], true_groups[key]
        matches = _match_intervals([event for _, event in p], [event for _, event in g],
                                   maximize_overlap=maximize_overlap)
        yield from ((p[i][0], g[j][0]) for i, j in matches)


def kendall_tau_location_order(
    predicted: Sequence[dict], truth: Sequence[dict], include_type: bool = True, include_cells: bool = True,
) -> float:
    return _kendall_tau_from_true_positions(matched_episode_order(predicted, truth, include_cells, include_type))


def spearman_location_order(
    predicted: Sequence[dict], truth: Sequence[dict], include_type: bool = True, include_cells: bool = True,
) -> float:
    return _spearman_from_true_positions(matched_episode_order(predicted, truth, include_cells, include_type))


def matched_location_order_count(
    predicted: Sequence[dict], truth: Sequence[dict], include_type: bool = True, include_cells: bool = True,
) -> int:
    return len(matched_episode_order(predicted, truth, include_cells, include_type))


def _kendall_tau_from_true_positions(true_positions_in_pred_order: Sequence[int]) -> float:
    n = len(true_positions_in_pred_order)
    if n < 2:
        return 0.0
    discordant = _count_inversions(list(true_positions_in_pred_order))
    total_pairs = n * (n - 1) // 2
    return (total_pairs - 2 * discordant) / total_pairs if total_pairs else 0.0


def _spearman_from_true_positions(true_positions_in_pred_order: Sequence[int]) -> float:
    n = len(true_positions_in_pred_order)
    if n < 2:
        return 0.0
    predicted_ranks = list(range(n))
    rank = {position: i for i, position in enumerate(sorted(true_positions_in_pred_order))}
    true_ranks = [rank[position] for position in true_positions_in_pred_order]
    mean_pred = (n - 1) / 2.0
    mean_true = sum(true_ranks) / n
    cov = sum((p - mean_pred) * (t - mean_true) for p, t in zip(predicted_ranks, true_ranks))
    pred_var = sum((p - mean_pred) ** 2 for p in predicted_ranks)
    true_var = sum((t - mean_true) ** 2 for t in true_ranks)
    denom = (pred_var * true_var) ** 0.5
    return cov / denom if denom else 0.0


def _count_inversions(values: list[int]) -> int:
    if len(values) < 2:
        return 0
    tree = [0] * (max(values) + 2)

    def add(index: int) -> None:
        while index < len(tree):
            tree[index] += 1
            index += index & -index

    def prefix_sum(index: int) -> int:
        total = 0
        while index > 0:
            total += tree[index]
            index -= index & -index
        return total

    inversions = 0
    processed = 0
    for value in values:
        rank = int(value) + 1
        inversions += processed - prefix_sum(rank)
        add(rank)
        processed += 1
    return inversions
