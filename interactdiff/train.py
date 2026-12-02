from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import torch
from torch.utils.data import DataLoader, Subset

from interactdiff.data.event_dataset import DEFAULT_DATA_DIR, EventTrajectoryDataset, dataset_diagnostics
from interactdiff.data.toy_events import ToyConfig, ToyEventDataset
from interactdiff.preprocessing.reachability import vocabulary_hash
from interactdiff.models.interactdiff import EventMaskedDiffusionModel
from interactdiff.utils.reproducibility import seed_everything


def build_dataset(args, split: str = "train"):
    if args.toy:
        return ToyEventDataset(
            ToyConfig(
                horizon_steps=args.horizon_steps,
                past_event_len=args.past_event_len,
                future_event_slots=args.future_event_slots,
            )
        )
    return EventTrajectoryDataset(
        data_dir=args.data_dir,
        horizon_steps=args.horizon_steps,
        past_event_len=args.past_event_len,
        future_event_slots=args.future_event_slots,
        anchor_stride=args.anchor_stride,
        max_agents=args.max_agents,
        max_samples=args.max_samples,
        split=split,
        train_days=args.train_days,
        val_days=args.val_days,
        heldout_agent_ratio=args.heldout_agent_ratio,
        agent_split_seed=args.agent_split_seed,
        test_agent_partition=args.test_agent_partition,
        lazy_samples=getattr(args, "lazy_samples", False),
    )


def build_train_val_datasets(args):
    if args.toy:
        dataset = build_dataset(args, split="all")
        val_size = max(1, int(len(dataset) * 0.1))
        train_size = len(dataset) - val_size
        return Subset(dataset, range(train_size)), Subset(dataset, range(train_size, len(dataset)))
    return build_dataset(args, split="train"), build_dataset(args, split="val")


def infer_num_cell_tokens(dataset) -> tuple[int, int]:
    if hasattr(dataset, "num_cell_tokens"):
        return int(dataset.num_cell_tokens), int(dataset.mask_cell_id)
    max_cell = 0
    for sample in dataset:
        max_cell = max(max_cell, int(sample["current_cell"]))
        max_cell = max(max_cell, int(sample["past_event_cells"].max()))
        max_cell = max(max_cell, int(sample["future_departure_event_cells"].max()))
    return max_cell + 2, max_cell + 1


def move_batch(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def average_metrics(rows: Iterable[dict]) -> dict:
    rows = list(rows)
    if not rows:
        return {}
    keys = rows[0].keys()
    return {key: sum(float(row[key]) for row in rows) / len(rows) for key in keys}


def evaluate_loss(model, loader, device) -> dict:
    model.eval()
    metrics = []
    with torch.no_grad():
        for batch in loader:
            batch = move_batch(batch, device)
            out = model(
                batch["past_event_cells"],
                batch["past_event_duration_bins"],
                batch["current_cell"],
                batch["elapsed_current_dwell_bin"],
                batch["remaining_current_dwell_bin"],
                batch["future_departure_event_cells"],
                batch["future_departure_event_duration_bins"],
                batch["future_departure_event_mask"],
                time_of_day=batch.get("time_of_day"),
                day_of_week=batch.get("day_of_week"),
                remaining_current_dwell_steps=batch["remaining_current_dwell_steps"],
            )
            metrics.append({"loss": float(out["loss"].detach().cpu()), **out["metrics"]})
    return average_metrics(metrics)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train event-level masked diffusion mobility model")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--toy", action="store_true")
    parser.add_argument("--horizon-steps", type=int, default=10)
    parser.add_argument("--past-event-len", type=int, default=16)
    parser.add_argument("--future-event-slots", type=int, default=5)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--diffusion-steps", type=int, default=50)
    parser.add_argument("--lambda-dur", type=float, default=1.0)
    parser.add_argument("--lambda-remain", type=float, default=1.0)
    parser.add_argument("--no-time", action="store_true", help="Disable time-of-day and day-of-week embeddings.")
    parser.add_argument("--disable-causal-future-decoder", action="store_true")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--log-every", type=int, default=0, help="Print training progress every N batches; 0 keeps epoch-only logging")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--anchor-stride", type=int, default=10)
    parser.add_argument("--max-agents", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--train-days", type=int, default=20)
    parser.add_argument("--val-days", type=int, default=5)
    parser.add_argument("--heldout-agent-ratio", type=float, default=0.0,
                        help="Fraction of agents reserved for heldout testing.")
    parser.add_argument("--agent-split-seed", type=int, default=42)
    parser.add_argument("--test-agent-partition", choices=["non_heldout", "heldout", "all"], default="heldout")
    parser.add_argument("--output-dir", default="outputs/interactdiff")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    seed_everything(args.seed)

    train_ds, val_ds = build_train_val_datasets(args)
    if len(train_ds) < 1 or len(val_ds) < 1:
        raise RuntimeError("Train and validation splits must both contain samples")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    num_cell_tokens, mask_cell_id = infer_num_cell_tokens(train_ds)
    model = EventMaskedDiffusionModel(
        num_cells=num_cell_tokens,
        num_duration_bins=9,
        past_event_len=args.past_event_len,
        future_event_slots=args.future_event_slots,
        horizon_steps=args.horizon_steps,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dropout=args.dropout,
        diffusion_steps=args.diffusion_steps,
        pad_cell_id=0,
        mask_cell_id=mask_cell_id,
        mask_duration_id=9,
        lambda_dur=args.lambda_dur,
        lambda_remain=args.lambda_remain,
        use_causal_future_decoder=not args.disable_causal_future_decoder,
        use_time=not args.no_time,
        use_eos=True,
        sampling_strategy="confidence_unmask",
    )
    device = torch.device(args.device)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    if not args.toy:
        config["vocabulary_sha256"] = vocabulary_hash(args.data_dir)
    config.update(
        {
            "num_cell_tokens": num_cell_tokens,
            "mask_cell_id": mask_cell_id,
            "mask_duration_id": 9,
            "num_duration_bins": 9,
            "model_version": 2,
            "use_eos": True,
            "sampling_strategy": "confidence_unmask",
            "use_exact_remaining_dwell": True,
            "use_causal_future_decoder": not args.disable_causal_future_decoder,
            "use_time": not args.no_time,
        }
    )
    (output_dir / "config.json").write_text(json.dumps(config, indent=2))

    best_val = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_metrics = []
        for batch_index, batch in enumerate(train_loader):
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            out = model(
                batch["past_event_cells"],
                batch["past_event_duration_bins"],
                batch["current_cell"],
                batch["elapsed_current_dwell_bin"],
                batch["remaining_current_dwell_bin"],
                batch["future_departure_event_cells"],
                batch["future_departure_event_duration_bins"],
                batch["future_departure_event_mask"],
                time_of_day=batch.get("time_of_day"),
                day_of_week=batch.get("day_of_week"),
                remaining_current_dwell_steps=batch["remaining_current_dwell_steps"],
            )
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_metrics.append({"loss": float(out["loss"].detach().cpu()), **out["metrics"]})
            if args.log_every and (batch_index+1) % args.log_every == 0:
                print(f'epoch={epoch} batch={batch_index+1}/{len(train_loader)} loss={float(out["loss"].detach()):.5f}', flush=True)
        val_metrics = evaluate_loss(model, val_loader, device)
        train_avg = average_metrics(train_metrics)
        print(f"epoch={epoch} train={json.dumps(train_avg, sort_keys=True)} val={json.dumps(val_metrics, sort_keys=True)}")
        if val_metrics.get("loss", float("inf")) < best_val:
            best_val = val_metrics["loss"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": config,
                    "val_metrics": val_metrics,
                },
                output_dir / "best.pt",
            )
    torch.save({"model_state_dict": model.state_dict(), "config": config}, output_dir / "last.pt")
    if hasattr(train_ds, "samples"):
        print("train_diagnostics=" + json.dumps(dataset_diagnostics(train_ds), sort_keys=True))
        print("val_diagnostics=" + json.dumps(dataset_diagnostics(val_ds), sort_keys=True))
    else:
        print("diagnostics=" + json.dumps({"num_train_samples": len(train_ds), "num_val_samples": len(val_ds)}, sort_keys=True))


if __name__ == "__main__":
    main()
