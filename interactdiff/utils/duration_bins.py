from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import torch


DEFAULT_BIN_EDGES = (0, 1, 2, 4, 8, 16, 32, 64)
DEFAULT_BIN_REPRESENTATIVES = (0, 1, 2, 4, 8, 16, 32, 64, 128)


@dataclass(frozen=True)
class DurationBinConfig:
    edges: Sequence[int] = DEFAULT_BIN_EDGES
    representatives: Sequence[int] = DEFAULT_BIN_REPRESENTATIVES
    overflow_cap: int = 128

    @property
    def num_bins(self) -> int:
        return len(self.edges) + 1


def duration_to_bin(
    dwell_steps: int,
    allow_zero: bool = False,
    config: DurationBinConfig = DurationBinConfig(),
) -> int:
    dwell_steps = int(dwell_steps)
    if dwell_steps < 0:
        raise ValueError(f"dwell_steps must be non-negative, got {dwell_steps}")
    if dwell_steps == 0:
        if allow_zero:
            return 0
        raise ValueError("duration bin 0 is reserved for zero remaining dwell")
    for idx, edge in enumerate(config.edges):
        if dwell_steps <= edge:
            return idx
    return len(config.edges)


def bin_to_duration(
    duration_bin: int,
    config: DurationBinConfig = DurationBinConfig(),
) -> int:
    duration_bin = int(duration_bin)
    if duration_bin < 0 or duration_bin >= config.num_bins:
        raise ValueError(f"duration_bin must be in [0, {config.num_bins}), got {duration_bin}")
    if duration_bin == config.num_bins - 1:
        return int(config.overflow_cap)
    return int(config.representatives[duration_bin])


def batch_duration_to_bin(
    dwell_steps: torch.Tensor | Iterable[int],
    allow_zero: bool = False,
    config: DurationBinConfig = DurationBinConfig(),
) -> torch.Tensor:
    if isinstance(dwell_steps, torch.Tensor):
        values = dwell_steps.detach().cpu().view(-1).tolist()
        shape = dwell_steps.shape
        device = dwell_steps.device
    else:
        values = list(dwell_steps)
        shape = (len(values),)
        device = None
    out = torch.tensor(
        [duration_to_bin(v, allow_zero=allow_zero, config=config) for v in values],
        dtype=torch.long,
        device=device,
    )
    return out.view(shape)


def batch_bin_to_duration(
    duration_bins: torch.Tensor | Iterable[int],
    config: DurationBinConfig = DurationBinConfig(),
) -> torch.Tensor:
    if isinstance(duration_bins, torch.Tensor):
        values = duration_bins.detach().cpu().view(-1).tolist()
        shape = duration_bins.shape
        device = duration_bins.device
    else:
        values = list(duration_bins)
        shape = (len(values),)
        device = None
    out = torch.tensor(
        [bin_to_duration(v, config=config) for v in values],
        dtype=torch.long,
        device=device,
    )
    return out.view(shape)

