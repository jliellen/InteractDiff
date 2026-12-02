from __future__ import annotations

import hashlib
from typing import Iterable


# Existing checkpoints, caches, and frozen data use these names on disk.
_LEGACY_PARTITIONS = {"non_heldout": "seen", "heldout": "unseen"}


def normalize_agent_split_metadata(metadata: dict) -> dict:
    """Use the current cohort names when reading saved artifacts."""
    normalized = dict(metadata)
    legacy_fields = {
        "heldout_agent_ratio": "unseen_agent_ratio",
        **{
            f"{partition}_agent_ids": f"{old}_agent_ids"
            for partition, old in _LEGACY_PARTITIONS.items()
        },
    }
    for field, old in legacy_fields.items():
        if old in normalized:
            old_value = normalized.pop(old)
            normalized.setdefault(field, old_value)
    current_partitions = {old: partition for partition, old in _LEGACY_PARTITIONS.items()}
    for field in ("test_agent_partition", "validation_agent_partition"):
        if field in normalized:
            value = normalized[field]
            normalized[field] = current_partitions.get(value, value)
    return normalized


def legacy_window_key(split: str, partition: str) -> str:
    return f"{split}_{_LEGACY_PARTITIONS.get(partition, partition)}"


def deterministic_agent_partition(
    agent_ids: Iterable[int],
    heldout_ratio: float = 0.0,
    seed: int = 42,
) -> tuple[set[int], set[int]]:
    """Return deterministic (non_heldout, heldout) agent-id sets with an exact holdout size."""
    ids = sorted({int(agent_id) for agent_id in agent_ids})
    ratio = float(heldout_ratio)
    if not 0.0 <= ratio < 1.0:
        raise ValueError("heldout_ratio must be in [0, 1)")
    if not ids or ratio == 0.0:
        return set(ids), set()

    holdout_count = max(1, int(len(ids) * ratio + 0.5))
    holdout_count = min(holdout_count, len(ids) - 1)

    def rank(agent_id: int) -> tuple[bytes, int]:
        payload = f"{int(seed)}:{int(agent_id)}".encode("utf-8")
        return hashlib.blake2b(payload, digest_size=16).digest(), int(agent_id)

    heldout = set(sorted(ids, key=rank)[:holdout_count])
    return set(ids) - heldout, heldout
