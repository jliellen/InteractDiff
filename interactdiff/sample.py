from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from interactdiff.data.event_dataset import DEFAULT_DATA_DIR, EventTrajectoryDataset
from interactdiff.data.toy_events import ToyConfig, ToyEventDataset
from interactdiff.models.interactdiff import EventMaskedDiffusionModel


def load_model(checkpoint_path: str | Path, device: torch.device) -> EventMaskedDiffusionModel:
    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg = ckpt["config"]
    model = EventMaskedDiffusionModel(
        num_cells=int(cfg["num_cell_tokens"]),
        num_duration_bins=9,
        past_event_len=int(cfg["past_event_len"]),
        future_event_slots=int(cfg["future_event_slots"]),
        horizon_steps=int(cfg["horizon_steps"]),
        d_model=int(cfg["d_model"]),
        n_heads=int(cfg["n_heads"]),
        n_layers=int(cfg["n_layers"]),
        dropout=float(cfg["dropout"]),
        diffusion_steps=int(cfg["diffusion_steps"]),
        pad_cell_id=0,
        mask_cell_id=int(cfg["mask_cell_id"]),
        lambda_dur=float(cfg.get("lambda_dur", 1.0)),
        lambda_remain=float(cfg.get("lambda_remain", 1.0)),
        use_causal_future_decoder=bool(cfg.get("use_causal_future_decoder", False)),
        use_time=bool(cfg.get("use_time", True)),
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.to(device)
    return model


def build_dataset(args, cfg):
    if args.toy:
        return ToyEventDataset(
            ToyConfig(
                horizon_steps=int(cfg["horizon_steps"]),
                past_event_len=int(cfg["past_event_len"]),
                future_event_slots=int(cfg["future_event_slots"]),
            )
        )
    return EventTrajectoryDataset(
        data_dir=args.data_dir,
        horizon_steps=int(cfg["horizon_steps"]),
        past_event_len=int(cfg["past_event_len"]),
        future_event_slots=int(cfg["future_event_slots"]),
        anchor_stride=args.anchor_stride,
        max_agents=args.max_agents,
        max_samples=args.max_samples,
        split="all",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample dense futures from a trained event diffusion checkpoint")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--toy", action="store_true", help="Sample from the small built-in toy dataset.")
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--anchor-stride", type=int, default=10)
    parser.add_argument("--max-agents", type=int, default=2)
    parser.add_argument("--max-samples", type=int, default=64)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    cfg = ckpt["config"]
    model = load_model(args.checkpoint, device)
    dataset = build_dataset(args, cfg)
    loader = DataLoader(dataset, batch_size=args.num_samples, shuffle=False)
    batch = next(iter(loader))
    pred = model.sample_batch(batch)
    rows = []
    for idx in range(min(args.num_samples, len(batch["current_cell"]))):
        rows.append(
            {
                "agent_id": int(batch["agent_id"][idx]),
                "window_id": int(batch["window_id"][idx]),
                "current_cell": int(batch["current_cell"][idx]),
                "predicted_remaining_current_dwell_steps": int(pred["predicted_remaining_current_dwell_steps"][idx]),
                "predicted_departure_events": pred["predicted_departure_events"][idx],
                "predicted_dense_cells": pred["predicted_dense_cells"][idx].tolist(),
                "target_dense_cells": batch["target_dense_cells"][idx].tolist()
                if "target_dense_cells" in batch
                else None,
            }
        )
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
