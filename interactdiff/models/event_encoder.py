from __future__ import annotations

import torch
from torch import nn


class EventHistoryEncoder(nn.Module):
    def __init__(
        self,
        num_cells: int,
        num_duration_bins: int,
        past_event_len: int,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 4,
        dropout: float = 0.1,
        pad_cell_id: int = 0,
        use_time: bool = True,
    ):
        super().__init__()
        self.pad_cell_id = int(pad_cell_id)
        self.use_time = bool(use_time)
        self.cell_embedding = nn.Embedding(num_cells, d_model, padding_idx=pad_cell_id)
        self.duration_embedding = nn.Embedding(num_duration_bins, d_model, padding_idx=0)
        self.position_embedding = nn.Embedding(past_event_len, d_model)
        self.time_of_day_embedding = nn.Embedding(288, d_model) if use_time else None
        self.day_of_week_embedding = nn.Embedding(7, d_model) if use_time else None
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.pool = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )

    def forward(
        self,
        past_event_cells: torch.Tensor,
        past_event_duration_bins: torch.Tensor,
        current_cell: torch.Tensor,
        elapsed_current_dwell_bin: torch.Tensor,
        time_of_day: torch.Tensor | None = None,
        day_of_week: torch.Tensor | None = None,
    ) -> dict:
        batch_size, seq_len = past_event_cells.shape
        positions = torch.arange(seq_len, device=past_event_cells.device).unsqueeze(0)
        event_hidden = (
            self.cell_embedding(past_event_cells)
            + self.duration_embedding(past_event_duration_bins)
            + self.position_embedding(positions)
        )
        padding_mask = past_event_cells.eq(self.pad_cell_id)
        encoder_padding_mask = padding_mask.clone()
        all_pad_rows = encoder_padding_mask.all(dim=1)
        if all_pad_rows.any():
            encoder_padding_mask[all_pad_rows] = False
        history_hidden = self.encoder(event_hidden, src_key_padding_mask=encoder_padding_mask)
        valid = (~padding_mask).unsqueeze(-1).float()
        denom = valid.sum(dim=1).clamp_min(1.0)
        past_pooled = (history_hidden * valid).sum(dim=1) / denom

        current_state_embedding = (
            self.cell_embedding(current_cell) + self.duration_embedding(elapsed_current_dwell_bin)
        )
        if self.use_time and time_of_day is not None and self.time_of_day_embedding is not None:
            current_state_embedding = current_state_embedding + self.time_of_day_embedding(
                time_of_day.clamp_min(0).remainder(288)
            )
        if self.use_time and day_of_week is not None and self.day_of_week_embedding is not None:
            current_state_embedding = current_state_embedding + self.day_of_week_embedding(
                day_of_week.clamp_min(0).remainder(7)
            )
        history_pooled = self.pool(torch.cat([past_pooled, current_state_embedding], dim=-1))
        return {
            "history_hidden": history_hidden,
            "history_pooled": history_pooled,
            "current_state_embedding": current_state_embedding,
            "history_padding_mask": encoder_padding_mask,
        }
