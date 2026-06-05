from __future__ import annotations

from typing import Sequence

import torch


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
    key = (
        int(event["agent_u"]),
        int(event["agent_v"]),
    )
    if include_type:
        key += (str(event.get("interaction_type", "")),)
    if include_cells:
        key += (int(event.get("cell_u", -1)), int(event.get("cell_v", -1)))
    return key


def _occurrence_order(events: Sequence[dict], key_fn) -> dict:
    counts = {}
    order = {}
    for idx, event in enumerate(events):
        key = key_fn(event)
        occurrence_idx = counts.get(key, 0)
        counts[key] = occurrence_idx + 1
        order[(key, occurrence_idx)] = idx
    return order


def kendall_tau_location_order(
    predicted: Sequence[dict],
    truth: Sequence[dict],
    include_type: bool = True,
    include_cells: bool = True,
) -> float:
    """Compare interaction order only after pair/type/location are correct.

    Start/end steps are intentionally excluded from the matching key. The
    ordering metric should evaluate whether correctly identified interactions
    are ordered correctly, not become trivial by matching only already exact
    time intervals.
    """
    key_fn = lambda event: interaction_location_key(
        event,
        include_type=include_type,
        include_cells=include_cells,
    )
    true_order = _occurrence_order(truth, key_fn)
    pred_order = _occurrence_order(predicted, key_fn)
    keys = [key for key in pred_order if key in true_order]
    return _kendall_tau_from_true_positions([true_order[key] for key in keys])


def spearman_location_order(
    predicted: Sequence[dict],
    truth: Sequence[dict],
    include_type: bool = True,
    include_cells: bool = True,
) -> float:
    """Spearman rank correlation over matched pair/type/location events."""
    key_fn = lambda event: interaction_location_key(
        event,
        include_type=include_type,
        include_cells=include_cells,
    )
    true_order = _occurrence_order(truth, key_fn)
    pred_order = _occurrence_order(predicted, key_fn)
    keys = [key for key in pred_order if key in true_order]
    return _spearman_from_true_positions([true_order[key] for key in keys])


def matched_location_order_count(
    predicted: Sequence[dict],
    truth: Sequence[dict],
    include_type: bool = True,
    include_cells: bool = True,
) -> int:
    key_fn = lambda event: interaction_location_key(
        event,
        include_type=include_type,
        include_cells=include_cells,
    )
    true_order = _occurrence_order(truth, key_fn)
    pred_order = _occurrence_order(predicted, key_fn)
    return sum(1 for key in pred_order if key in true_order)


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
    true_ranks = [float(v) for v in true_positions_in_pred_order]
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
    seen = 0
    for value in values:
        rank = int(value) + 1
        inversions += seen - prefix_sum(rank)
        add(rank)
        seen += 1
    return inversions
