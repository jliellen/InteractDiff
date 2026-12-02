from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace

import numpy as np
import torch

from interactdiff.utils.duration_bins import bin_to_duration
from interactdiff.utils.event_expand import expand_departure_events_to_dense
from interactdiff.inference.sparse_cell_head import (
    allowed_cell_ids, denoise_hidden, sparse_candidates,
)


@dataclass
class PathHypothesis:
    remaining_dwell: int
    events: list[tuple[int, int]] = field(default_factory=list)
    duration_bins: list[int] = field(default_factory=list)
    cell_probs: list[float] = field(default_factory=list)
    dwell_probs: list[float] = field(default_factory=list)
    log_trace_score: float = 0.0
    mean_log_trace_score: float = 0.0
    weight: float = 0.0
    dense_trajectory: np.ndarray | None = None
    finished: bool = False
    is_original_greedy: bool = False
    remaining_dwell_probability: float | None = None
    remaining_dwell_class: int | None = None


def finalize_paths(paths, current_cell, horizon_steps, num_hypotheses, path_temperature=1.0):
    if num_hypotheses < 1 or not math.isfinite(path_temperature) or path_temperature <= 0:
        raise ValueError("Positive hypothesis count and finite positive path temperature required")
    unique = {}
    for path in paths:
        dense = np.asarray(expand_departure_events_to_dense(current_cell, path.remaining_dwell,
            path.events, horizon_steps), dtype=np.int32)
        key = tuple(dense)
        candidate = replace(path, dense_trajectory=dense, finished=True)
        # Keep the best trace for a semantic path, never weight it by duplicate count.
        pinned = candidate.is_original_greedy or (key in unique and unique[key].is_original_greedy)
        if key not in unique or candidate.mean_log_trace_score > unique[key].mean_log_trace_score:
            unique[key] = candidate
        unique[key].is_original_greedy = pinned
    retained = sorted(unique.values(), key=lambda path: -path.mean_log_trace_score)[:num_hypotheses]
    greedy = [p for p in unique.values() if p.is_original_greedy]
    if len(greedy) > 1:
        raise ValueError("Only one original greedy trajectory may be pinned")
    if greedy and not any(p.is_original_greedy for p in retained):
        retained[-1] = greedy[0]
        retained.sort(key=lambda path: -path.mean_log_trace_score)
    weights = torch.softmax(torch.tensor([p.mean_log_trace_score for p in retained], dtype=torch.float64) / path_temperature, dim=0)
    if not torch.isfinite(weights).all() or abs(float(weights.sum()) - 1) > 1e-8:
        raise ValueError("Nonfinite or unnormalized trace weights")
    for path, weight in zip(retained, weights.tolist()): path.weight = weight
    return retained


class InteractDiffPPDecoder:
    """Bounded left-to-right search using only reachable cells and EOS."""

    def __init__(self, model, reachability, num_hypotheses=10):
        if num_hypotheses < 2:
            raise ValueError("The hypothesis cap must allow both remaining-dwell branches")
        if not model.use_eos:
            raise ValueError("InteractDiff++ requires an InteractDiff checkpoint with EOS")
        self.model = model
        self.reachability = reachability
        self.num_hypotheses = num_hypotheses

    @torch.no_grad()
    def sample_batch(self, batch, *, baseline=None):
        from interactdiff.inference.trace_scoring import path_is_reachable, replay_reachable_greedy

        model = self.model.eval()
        device = next(model.parameters()).device
        batch = {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}
        encoded = model.encoder(
            batch["past_event_cells"], batch["past_event_duration_bins"], batch["current_cell"],
            batch["elapsed_current_dwell_bin"], time_of_day=batch.get("time_of_day"),
            day_of_week=batch.get("day_of_week"),
        )
        logits = model.remaining_head(torch.cat([encoded["history_pooled"], encoded["current_state_embedding"]], dim=-1))
        probabilities = logits.softmax(-1)
        classes = logits.argsort(dim=-1, descending=True, stable=True)[:, :2]
        steps = model._remaining_class_to_steps(classes).clamp(0, model.horizon_steps)
        beams = []
        for remaining, selected, weights in zip(steps.tolist(), classes.tolist(),
                                                probabilities.gather(1, classes).tolist()):
            paths = []
            for dwell, cls, probability in zip(remaining, selected, weights):
                log_probability = math.log(max(probability, 1e-12))
                paths.append(PathHypothesis(
                    dwell, finished=dwell >= model.horizon_steps, remaining_dwell_class=cls,
                    remaining_dwell_probability=probability, log_trace_score=log_probability,
                    mean_log_trace_score=log_probability,
                ))
            beams.append(paths)

        current_cells = batch["current_cell"].tolist()
        slots = model.future_event_slots
        for slot in range(slots):
            active = [(owner, path) for owner, paths in enumerate(beams) for path in paths if not path.finished]
            if not active:
                break
            owners = torch.tensor([owner for owner, _ in active], device=device)
            cells, durations = model._initial_noisy_future(len(active), device)
            allowed = []
            for row, (owner, path) in enumerate(active):
                if path.events:
                    cells[row, :slot] = torch.tensor([cell for cell, _ in path.events], device=device)
                    durations[row, :slot] = torch.tensor(path.duration_bins, device=device)
                previous = path.events[-1][0] if path.events else current_cells[owner]
                allowed.append(allowed_cell_ids(model, self.reachability, previous))
            noise = math.ceil(model.diffusion_steps * (slots - slot) / slots)
            hidden = denoise_hidden(
                model.denoiser, cells, durations, torch.full((len(active),), noise, dtype=torch.long, device=device),
                encoded["history_hidden"][owners], encoded["history_pooled"][owners],
                encoded["current_state_embedding"][owners], history_padding_mask=encoded["history_padding_mask"][owners],
            )[:, slot]
            dwell_probabilities = model.denoiser.duration_head(hidden).softmax(-1)
            p_cell, next_cells = sparse_candidates(model, hidden, allowed, width=3)
            # Keep the original softmax mass for positive dwell bins.
            p_dwell, dwell_bins = dwell_probabilities[:, 1:].topk(min(2, dwell_probabilities.shape[-1] - 1), dim=-1)
            p_cell, next_cells = p_cell.tolist(), next_cells.tolist()
            p_dwell, dwell_bins = p_dwell.tolist(), (dwell_bins + 1).tolist()
            expanded = [[path for path in paths if path.finished] for paths in beams]
            for row, (owner, path) in enumerate(active):
                for cell, cell_prob in zip(next_cells[row], p_cell[row]):
                    if cell_prob <= 0:
                        continue
                    eos = cell == model.pad_cell_id
                    choices = [(None, None)] if eos else zip(dwell_bins[row], p_dwell[row])
                    for dwell_bin, dwell_prob in choices:
                        events = path.events if eos else path.events + [(cell, bin_to_duration(dwell_bin))]
                        cell_probs = path.cell_probs + [cell_prob]
                        dwell_probs = path.dwell_probs if eos else path.dwell_probs + [dwell_prob]
                        score = path.log_trace_score + math.log(max(cell_prob, 1e-12))
                        if not eos:
                            score += math.log(max(dwell_prob, 1e-12))
                        expanded[owner].append(PathHypothesis(
                            path.remaining_dwell, events=events,
                            remaining_dwell_probability=path.remaining_dwell_probability,
                            remaining_dwell_class=path.remaining_dwell_class,
                            duration_bins=path.duration_bins if eos else path.duration_bins + [dwell_bin],
                            cell_probs=cell_probs, dwell_probs=dwell_probs, log_trace_score=score,
                            mean_log_trace_score=score / (1 + len(cell_probs) + len(dwell_probs)),
                            finished=eos or path.remaining_dwell + sum(d for _, d in events) >= model.horizon_steps,
                        ))
            beams = [sorted(paths, key=lambda p: -p.mean_log_trace_score)[:self.num_hypotheses] for paths in expanded]

        if baseline is None:
            baseline = model.sample_batch(batch, return_event_tokens=True)
        greedy_paths = replay_reachable_greedy(model, self.reachability, batch, baseline, encoded)
        results = []
        for paths, greedy, current in zip(beams, greedy_paths, current_cells):
            if greedy is not None:
                paths.append(greedy)
            retained = finalize_paths(paths, current, model.horizon_steps, self.num_hypotheses)
            if not all(path_is_reachable(path, current, self.reachability) for path in retained):
                raise AssertionError("A retained forecast uses an unreachable cell")
            if greedy is not None and not any(
                path.is_original_greedy and np.array_equal(path.dense_trajectory, greedy.dense_trajectory)
                for path in retained
            ):
                raise AssertionError("A feasible greedy forecast was lost during deduplication")
            results.append(retained)
        return results
