from __future__ import annotations

import torch
from torch import nn


class EventDenoiser(nn.Module):
    def __init__(
        self,
        num_cells: int,
        num_duration_bins: int,
        future_event_slots: int,
        num_duration_input_tokens: int | None = None,
        diffusion_steps: int = 50,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 4,
        dropout: float = 0.1,
        pad_cell_id: int = 0,
        use_causal_future_decoder: bool = False,
    ):
        super().__init__()
        self.pad_cell_id = int(pad_cell_id)
        self.future_event_slots = int(future_event_slots)
        self.use_causal_future_decoder = bool(use_causal_future_decoder)
        self.cell_embedding = nn.Embedding(num_cells, d_model, padding_idx=pad_cell_id)
        self.duration_embedding = nn.Embedding(
            int(num_duration_input_tokens or num_duration_bins),
            d_model,
            padding_idx=0,
        )
        self.position_embedding = nn.Embedding(future_event_slots, d_model)
        self.diffusion_embedding = nn.Embedding(diffusion_steps + 1, d_model)
        self.history_proj = nn.Linear(d_model, d_model)
        self.current_proj = nn.Linear(d_model, d_model)
        layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.cell_head = nn.Linear(d_model, num_cells)
        self.duration_head = nn.Linear(d_model, num_duration_bins)

    def causal_future_mask(self, seq_len: int, device: torch.device) -> torch.Tensor | None:
        if not self.use_causal_future_decoder:
            return None
        return torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=device),
            diagonal=1,
        )

    def forward(
        self,
        noisy_future_event_cells: torch.Tensor,
        noisy_future_event_duration_bins: torch.Tensor,
        diffusion_step: torch.Tensor,
        history_hidden: torch.Tensor,
        history_pooled: torch.Tensor,
        current_state_embedding: torch.Tensor,
        history_padding_mask: torch.Tensor | None = None,
    ) -> dict:
        batch_size, seq_len = noisy_future_event_cells.shape
        positions = torch.arange(seq_len, device=noisy_future_event_cells.device).unsqueeze(0)
        diffusion_step = diffusion_step.clamp_min(0).clamp_max(self.diffusion_embedding.num_embeddings - 1)
        global_condition = (
            self.diffusion_embedding(diffusion_step).unsqueeze(1)
            + self.history_proj(history_pooled).unsqueeze(1)
            + self.current_proj(current_state_embedding).unsqueeze(1)
        )
        tgt = (
            self.cell_embedding(noisy_future_event_cells)
            + self.duration_embedding(noisy_future_event_duration_bins)
            + self.position_embedding(positions)
            + global_condition
        )
        hidden = self.decoder(
            tgt=tgt,
            memory=history_hidden,
            tgt_mask=self.causal_future_mask(seq_len, noisy_future_event_cells.device),
            memory_key_padding_mask=history_padding_mask,
        )
        hidden = self.norm(hidden)
        return {
            "hidden": hidden,
            "cell_logits": self.cell_head(hidden),
            "duration_logits": self.duration_head(hidden),
        }
