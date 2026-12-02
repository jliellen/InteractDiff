from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F
from torch import nn

from interactdiff.models.event_denoiser import EventDenoiser
from interactdiff.models.event_encoder import EventHistoryEncoder
from interactdiff.utils.duration_bins import bin_to_duration
from interactdiff.utils.event_expand import expand_departure_events_to_dense, merge_consecutive_events


class EventMaskedDiffusionModel(nn.Module):
    def __init__(
        self,
        num_cells: int,
        num_duration_bins: int = 9,
        past_event_len: int = 16,
        future_event_slots: int = 5,
        horizon_steps: int = 10,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 4,
        dropout: float = 0.1,
        diffusion_steps: int = 50,
        pad_cell_id: int = 0,
        mask_cell_id: int | None = None,
        mask_duration_id: int | None = None,
        lambda_dur: float = 1.0,
        lambda_remain: float = 1.0,
        use_causal_future_decoder: bool = False,
        use_time: bool = True,
        use_eos: bool = True,
        sampling_strategy: str = "confidence_unmask",
    ):
        super().__init__()
        self.num_cells = int(num_cells)
        self.num_duration_bins = int(num_duration_bins)
        self.past_event_len = int(past_event_len)
        self.future_event_slots = int(future_event_slots)
        self.horizon_steps = int(horizon_steps)
        self.diffusion_steps = int(diffusion_steps)
        self.pad_cell_id = int(pad_cell_id)
        self.mask_cell_id = int(mask_cell_id if mask_cell_id is not None else num_cells - 1)
        self.mask_duration_id = int(mask_duration_id if mask_duration_id is not None else num_duration_bins)
        self.lambda_dur = float(lambda_dur)
        self.lambda_remain = float(lambda_remain)
        self.use_causal_future_decoder = bool(use_causal_future_decoder)
        self.use_time = bool(use_time)
        self.use_eos = bool(use_eos)
        self.sampling_strategy = str(sampling_strategy)
        if self.sampling_strategy not in {"confidence_unmask", "legacy_full_refine"}:
            raise ValueError("sampling_strategy must be confidence_unmask or legacy_full_refine")
        self.encoder = EventHistoryEncoder(
            num_cells=num_cells,
            num_duration_bins=num_duration_bins,
            past_event_len=past_event_len,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            dropout=dropout,
            pad_cell_id=pad_cell_id,
            use_time=use_time,
        )
        self.remaining_head = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, self.horizon_steps + 1),
        )
        self.denoiser = EventDenoiser(
            num_cells=num_cells,
            num_duration_bins=num_duration_bins,
            future_event_slots=future_event_slots,
            num_duration_input_tokens=max(num_duration_bins, self.mask_duration_id + 1),
            diffusion_steps=diffusion_steps,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            dropout=dropout,
            pad_cell_id=pad_cell_id,
            use_causal_future_decoder=use_causal_future_decoder,
        )

    def mask_probability(self, diffusion_step: torch.Tensor) -> torch.Tensor:
        return diffusion_step.float().clamp_min(1.0) / float(max(1, self.diffusion_steps))

    def prediction_mask(self, valid_event_mask: torch.Tensor) -> torch.Tensor:
        """Positions modeled by diffusion: valid events plus one EOS token."""
        valid_event_mask = valid_event_mask.bool()
        if not self.use_eos:
            return valid_event_mask
        prediction_mask = valid_event_mask.clone()
        event_counts = valid_event_mask.sum(dim=1)
        has_eos = event_counts < self.future_event_slots
        if has_eos.any():
            rows = torch.arange(valid_event_mask.shape[0], device=valid_event_mask.device)[has_eos]
            prediction_mask[rows, event_counts[has_eos]] = True
        return prediction_mask

    def corrupt(
        self,
        cells: torch.Tensor,
        duration_bins: torch.Tensor,
        prediction_mask: torch.Tensor,
        diffusion_step: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        prob = self.mask_probability(diffusion_step).view(-1, 1)
        random_mask = torch.rand_like(cells.float()).lt(prob) & prediction_mask
        any_valid = prediction_mask.any(dim=1)
        needs_mask = any_valid & ~random_mask.any(dim=1)
        if needs_mask.any():
            first_valid = prediction_mask.float().argmax(dim=1)
            random_mask[needs_mask, first_valid[needs_mask]] = True
        noisy_cells = cells.clone()
        noisy_durations = duration_bins.clone()
        noisy_cells[random_mask] = self.mask_cell_id
        noisy_durations[random_mask] = self.mask_duration_id
        return noisy_cells, noisy_durations, random_mask

    def forward(
        self,
        past_event_cells: torch.Tensor,
        past_event_duration_bins: torch.Tensor,
        current_cell: torch.Tensor,
        elapsed_current_dwell_bin: torch.Tensor,
        remaining_current_dwell_bin: torch.Tensor,
        future_departure_event_cells: torch.Tensor,
        future_departure_event_duration_bins: torch.Tensor,
        future_departure_event_mask: torch.Tensor,
        time_of_day: torch.Tensor | None = None,
        day_of_week: torch.Tensor | None = None,
        diffusion_step: torch.Tensor | None = None,
        remaining_current_dwell_steps: torch.Tensor | None = None,
    ) -> Dict[str, object]:
        encoded = self.encoder(
            past_event_cells,
            past_event_duration_bins,
            current_cell,
            elapsed_current_dwell_bin,
            time_of_day=time_of_day,
            day_of_week=day_of_week,
        )
        pooled = encoded["history_pooled"]
        current_state = encoded["current_state_embedding"]
        remaining_logits = self.remaining_head(torch.cat([pooled, current_state], dim=-1))
        remaining_target = self._remaining_target(
            remaining_current_dwell_bin,
            remaining_current_dwell_steps,
            remaining_logits.device,
        )
        loss_remain = F.cross_entropy(remaining_logits, remaining_target)

        batch_size = future_departure_event_cells.shape[0]
        if diffusion_step is None:
            diffusion_step = torch.randint(
                1,
                self.diffusion_steps + 1,
                (batch_size,),
                device=future_departure_event_cells.device,
            )
        valid_event_mask = future_departure_event_mask.bool()
        prediction_mask = self.prediction_mask(valid_event_mask)
        noisy_cells, noisy_durations, cell_loss_mask = self.corrupt(
            future_departure_event_cells,
            future_departure_event_duration_bins,
            prediction_mask,
            diffusion_step,
        )
        denoised = self.denoiser(
            noisy_cells,
            noisy_durations,
            diffusion_step,
            encoded["history_hidden"],
            pooled,
            current_state,
            history_padding_mask=encoded["history_padding_mask"],
        )
        cell_logits = denoised["cell_logits"]
        duration_logits = denoised["duration_logits"]
        duration_loss_mask = cell_loss_mask & valid_event_mask
        if cell_loss_mask.any():
            loss_cell = F.cross_entropy(
                cell_logits[cell_loss_mask],
                future_departure_event_cells[cell_loss_mask],
            )
        else:
            loss_cell = cell_logits.sum() * 0.0
        if duration_loss_mask.any():
            loss_duration = F.cross_entropy(
                duration_logits[duration_loss_mask],
                future_departure_event_duration_bins[duration_loss_mask],
            )
        else:
            loss_duration = duration_logits.sum() * 0.0
        loss = loss_cell + self.lambda_dur * loss_duration + self.lambda_remain * loss_remain
        metrics = self._metrics(
            remaining_logits,
            remaining_target,
            remaining_current_dwell_steps,
            cell_logits,
            duration_logits,
            future_departure_event_cells,
            future_departure_event_duration_bins,
            future_departure_event_mask,
            loss_remain,
            loss_cell,
            loss_duration,
        )
        return {
            "loss": loss,
            "remaining_current_dwell_logits": remaining_logits,
            "cell_logits": cell_logits,
            "duration_logits": duration_logits,
            "metrics": metrics,
        }

    def _remaining_target(
        self,
        remaining_current_dwell_bin: torch.Tensor,
        remaining_current_dwell_steps: torch.Tensor | None,
        device: torch.device,
    ) -> torch.Tensor:
        if remaining_current_dwell_steps is not None:
            return remaining_current_dwell_steps.to(device).long().clamp(0, self.horizon_steps)
        values = [
            min(bin_to_duration(int(v)), self.horizon_steps)
            for v in remaining_current_dwell_bin.detach().cpu()
        ]
        return torch.tensor(values, dtype=torch.long, device=device)

    def _remaining_class_to_steps(self, remaining_class: torch.Tensor) -> torch.Tensor:
        return remaining_class.long().clamp(0, self.horizon_steps)

    def _metrics(
        self,
        remaining_logits: torch.Tensor,
        remaining_target: torch.Tensor,
        remaining_target_steps: torch.Tensor | None,
        cell_logits: torch.Tensor,
        duration_logits: torch.Tensor,
        cell_target: torch.Tensor,
        duration_target: torch.Tensor,
        valid_mask: torch.Tensor,
        loss_remain: torch.Tensor,
        loss_cell: torch.Tensor,
        loss_duration: torch.Tensor,
    ) -> dict:
        with torch.no_grad():
            remaining_pred = remaining_logits.argmax(dim=-1)
            cell_pred = cell_logits.argmax(dim=-1)
            duration_pred = duration_logits.argmax(dim=-1)
            valid = valid_mask.bool()
            denom = valid.sum().clamp_min(1)
            cell_acc = ((cell_pred == cell_target) & valid).sum().float() / denom
            duration_acc = ((duration_pred == duration_target) & valid).sum().float() / denom
            exact = (((cell_pred == cell_target) & (duration_pred == duration_target)) | ~valid).all(dim=1)
            remain_pred_steps = self._remaining_class_to_steps(remaining_pred)
            if remaining_target_steps is not None:
                remain_target_steps = remaining_target_steps.to(remaining_logits.device).long().clamp(0, self.horizon_steps)
            else:
                remain_target_steps = self._remaining_class_to_steps(remaining_target)
            remain_mae = (remain_pred_steps - remain_target_steps).abs().float().mean()
        return {
            "loss_remain": float(loss_remain.detach().cpu()),
            "loss_cell": float(loss_cell.detach().cpu()),
            "loss_duration": float(loss_duration.detach().cpu()),
            "remaining_acc": float((remaining_pred == remaining_target).float().mean().detach().cpu()),
            "remaining_mae_steps": float(remain_mae.detach().cpu()),
            "cell_acc": float(cell_acc.detach().cpu()),
            "duration_acc": float(duration_acc.detach().cpu()),
            "event_exact_match": float(exact.float().mean().detach().cpu()),
        }

    @torch.no_grad()
    def sample_batch(
        self,
        batch: dict,
        candidate_masks: torch.Tensor | None = None,
        denoise_steps: int | None = None,
        return_event_tokens: bool = False,
    ) -> dict:
        self.eval()
        device = next(self.parameters()).device
        encoded = self.encoder(
            batch["past_event_cells"].to(device),
            batch["past_event_duration_bins"].to(device),
            batch["current_cell"].to(device),
            batch["elapsed_current_dwell_bin"].to(device),
            time_of_day=batch.get("time_of_day", None).to(device) if batch.get("time_of_day") is not None else None,
            day_of_week=batch.get("day_of_week", None).to(device) if batch.get("day_of_week") is not None else None,
        )
        current_cell = batch["current_cell"].to(device)
        remaining_logits = self.remaining_head(
            torch.cat([encoded["history_pooled"], encoded["current_state_embedding"]], dim=-1)
        )
        remaining_classes = remaining_logits.argmax(dim=-1)
        remaining_steps = self._remaining_class_to_steps(remaining_classes).clamp_min(0)
        batch_size = current_cell.shape[0]
        if self.sampling_strategy == "legacy_full_refine":
            cells, durations = self._legacy_full_refine(
                encoded,
                batch_size,
                candidate_masks,
                denoise_steps,
            )
        else:
            cells, durations = self._confidence_unmask(
                encoded,
                batch_size,
                candidate_masks,
                denoise_steps,
            )
        dense_predictions, departure_predictions = self._expand_predictions(
            current_cell,
            remaining_steps,
            cells,
            durations,
        )
        result = {
            "predicted_remaining_current_dwell_steps": remaining_steps.detach().cpu(),
            "predicted_remaining_current_dwell_classes": remaining_classes.detach().cpu(),
            "predicted_departure_events": departure_predictions,
            "predicted_dense_cells": torch.tensor(dense_predictions, dtype=torch.long),
        }
        if return_event_tokens:
            result["event_cell_tokens"] = cells.detach().cpu()
            result["event_duration_tokens"] = durations.detach().cpu()
        return result

    def _initial_noisy_future(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        cells = torch.full(
            (batch_size, self.future_event_slots),
            self.mask_cell_id,
            dtype=torch.long,
            device=device,
        )
        durations = torch.full(
            (batch_size, self.future_event_slots),
            self.mask_duration_id,
            dtype=torch.long,
            device=device,
        )
        return cells, durations

    def _cell_logits_for_sampling(
        self,
        logits: torch.Tensor,
        candidate_masks: torch.Tensor | None,
    ) -> torch.Tensor:
        logits = logits.clone()
        logits[..., self.mask_cell_id] = -1e9
        if not self.use_eos:
            logits[..., self.pad_cell_id] = -1e9
        if candidate_masks is not None:
            allowed = candidate_masks.to(logits.device).bool().clone()
            if self.use_eos:
                allowed[..., self.pad_cell_id] = True
            allowed[..., self.mask_cell_id] = False
            logits = logits.masked_fill(~allowed, -1e9)
        return logits

    def _legacy_full_refine(
        self,
        encoded: dict,
        batch_size: int,
        candidate_masks: torch.Tensor | None,
        denoise_steps: int | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = encoded["history_hidden"].device
        cells, durations = self._initial_noisy_future(batch_size, device)
        steps = denoise_steps or self.diffusion_steps
        for step in range(steps, 0, -1):
            diffusion_step = torch.full((batch_size,), step, dtype=torch.long, device=device)
            out = self.denoiser(
                cells,
                durations,
                diffusion_step,
                encoded["history_hidden"],
                encoded["history_pooled"],
                encoded["current_state_embedding"],
                history_padding_mask=encoded["history_padding_mask"],
            )
            cell_logits = self._cell_logits_for_sampling(out["cell_logits"], candidate_masks)
            cells = cell_logits.argmax(dim=-1)
            durations = out["duration_logits"].argmax(dim=-1).clamp_min(1)
            durations = torch.where(cells.eq(self.pad_cell_id), torch.zeros_like(durations), durations)
        return cells, durations

    def _confidence_unmask(
        self,
        encoded: dict,
        batch_size: int,
        candidate_masks: torch.Tensor | None,
        denoise_steps: int | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = encoded["history_hidden"].device
        cells, durations = self._initial_noisy_future(batch_size, device)
        num_iterations = max(1, int(denoise_steps or self.diffusion_steps))
        for iteration in range(num_iterations, 0, -1):
            target_mask_count = (
                (iteration - 1) * self.future_event_slots // num_iterations
            )
            unknown = cells.eq(self.mask_cell_id)
            reveal_counts = (unknown.sum(dim=1) - target_mask_count).clamp_min(0)
            if not reveal_counts.any():
                continue
            diffusion_value = max(
                1,
                (iteration * self.diffusion_steps + num_iterations - 1) // num_iterations,
            )
            diffusion_step = torch.full(
                (batch_size,),
                diffusion_value,
                dtype=torch.long,
                device=device,
            )
            out = self.denoiser(
                cells,
                durations,
                diffusion_step,
                encoded["history_hidden"],
                encoded["history_pooled"],
                encoded["current_state_embedding"],
                history_padding_mask=encoded["history_padding_mask"],
            )
            cell_logits = self._cell_logits_for_sampling(out["cell_logits"], candidate_masks)
            predicted_cells = cell_logits.argmax(dim=-1)
            predicted_durations = out["duration_logits"].argmax(dim=-1).clamp_min(1)
            predicted_durations = torch.where(
                predicted_cells.eq(self.pad_cell_id),
                torch.zeros_like(predicted_durations),
                predicted_durations,
            )
            confidence = cell_logits.amax(dim=-1) - torch.logsumexp(cell_logits, dim=-1)
            ranked_positions = confidence.masked_fill(~unknown, float("-inf")).argsort(
                dim=1,
                descending=True,
            )
            ranks = torch.empty_like(ranked_positions)
            ranks.scatter_(
                1,
                ranked_positions,
                torch.arange(self.future_event_slots, device=device).expand(batch_size, -1),
            )
            reveal = unknown & ranks.lt(reveal_counts.unsqueeze(1))
            cells = torch.where(reveal, predicted_cells, cells)
            durations = torch.where(reveal, predicted_durations, durations)

            positions = torch.arange(self.future_event_slots, device=device).unsqueeze(0)
            eos_positions = torch.where(
                cells.eq(self.pad_cell_id),
                positions,
                self.future_event_slots,
            )
            first_eos = eos_positions.amin(dim=1, keepdim=True)
            at_or_after_eos = positions.ge(first_eos)
            cells = torch.where(at_or_after_eos, self.pad_cell_id, cells)
            durations = torch.where(at_or_after_eos, torch.zeros_like(durations), durations)
        return cells, durations

    def _expand_predictions(
        self,
        current_cell: torch.Tensor,
        remaining_steps: torch.Tensor,
        cells: torch.Tensor,
        durations: torch.Tensor,
    ) -> tuple[list[list[int]], list[list[dict]]]:
        dense_predictions = []
        departure_predictions = []
        for row in range(current_cell.shape[0]):
            events = []
            remain = int(min(int(remaining_steps[row].detach().cpu()), self.horizon_steps))
            covered_steps = remain
            for cell_id, duration_bin in zip(cells[row].detach().cpu(), durations[row].detach().cpu()):
                cell_id = int(cell_id)
                if self.use_eos and cell_id == self.pad_cell_id:
                    break
                if cell_id in (self.pad_cell_id, self.mask_cell_id):
                    continue
                duration = max(1, bin_to_duration(int(duration_bin)))
                events.append({"cell_id": cell_id, "dwell_steps": duration})
                covered_steps += duration
                if self.use_eos and covered_steps >= self.horizon_steps:
                    break
            events = merge_consecutive_events(events)
            dense = expand_departure_events_to_dense(
                int(current_cell[row].detach().cpu()),
                remain,
                events if remain < self.horizon_steps else [],
                self.horizon_steps,
            )
            dense_predictions.append(dense)
            departure_predictions.append(events if remain < self.horizon_steps else [])
        return dense_predictions, departure_predictions
