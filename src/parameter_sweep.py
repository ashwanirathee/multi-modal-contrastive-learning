from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Dict, Iterable, List

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from dataset import MNISTDataset
from model import TriModalContrastiveModel

SWEEP_SPACE = {
    "batch_size": [128, 256],
    "lr": [1e-4, 3e-4, 5e-4, 1e-3],
    "temperature": [0.05, 0.07, 0.1],
    "weight_decay": [0.0, 1e-5, 1e-4],
    "embedding_dim": [64, 128],
    "dropout": [0.1, 0.25, 0.4],
}

SWEEP_PHASE1 = {
    "batch_size": [128, 256],
    "lr": [1e-4, 1e-3],
    "temperature": [0.05, 0.07],
}

# Regularization sweeps for Phase 2
REG_SWEEP = {
    "dropout": [0.1, 0.25, 0.4],
    "weight_decay": [0.0, 1e-5, 1e-4],
}

REG_SWEEP_SMALL = {
    "dropout": [0.1, 0.25],
    "weight_decay": [1e-5, 1e-4],
}


def train_epoch(model, train_loader, optimizer, device, epoch):
    model.train()
    total_loss = 0.0

    progress_bar = tqdm(train_loader, desc=f"Train {epoch}")

    for images, point_clouds, labels, text_ids in progress_bar:
        images = images.to(device)
        point_clouds = point_clouds.to(device)
        text_ids = text_ids.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        z_img, z_txt, z_pc = model(images, text_ids, point_clouds)
        loss = model.contrastive_loss(z_img, z_txt, z_pc)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        progress_bar.set_postfix({"loss": loss.item()})

    return total_loss / len(train_loader)


def evaluate_epoch(model, data_loader, device, desc):
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        progress_bar = tqdm(data_loader, desc=desc)
        for images, point_clouds, labels, text_ids in progress_bar:
            images = images.to(device)
            point_clouds = point_clouds.to(device)
            text_ids = text_ids.to(device)
            labels = labels.to(device)

            z_img, z_txt, z_pc = model(images, text_ids, point_clouds)
            loss = model.contrastive_loss(z_img, z_txt, z_pc)
            total_loss += loss.item()
            progress_bar.set_postfix({"loss": loss.item()})

    return total_loss / len(data_loader)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hyperparameter sweep for tri-modal contrastive training.")
    parser.add_argument("--num-epochs", type=int, default=3, help="Training epochs per configuration.")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on number of configurations to run (deterministic order).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("sweep_runs"),
        help="Directory to store checkpoints and JSON summaries.",
    )
    parser.add_argument(
        "--save-test-loss",
        action="store_true",
        help="When set, evaluate the best checkpoint on the test split after each run.",
    )
    parser.add_argument(
        "--mode",
        choices=["phased", "full"],
        default="phased",
        help="Use 'phased' two-stage sweep (default) or 'full' exhaustive grid sweep.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="How many top Phase-1 configs to take forward into Phase-2.",
    )
    parser.add_argument(
        "--reg-small",
        action="store_true",
        help="When set, use the smaller regularization grid (REG_SWEEP_SMALL) in Phase-2.",
    )
    return parser.parse_args()


def get_device() -> torch.device:
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_datasets(transform) -> Dict[str, MNISTDataset]:
    return {
        "train": MNISTDataset(
            mnist_root="../data",
            split="train",
            h5_path="train.h5",
            max_points=2048,
            image_transform=transform,
        ),
        "valid": MNISTDataset(
            mnist_root="../data",
            split="valid",
            h5_path="valid.h5",
            max_points=2048,
            image_transform=transform,
        ),
        "test": MNISTDataset(
            mnist_root="../data",
            split="test",
            h5_path="test.h5",
            max_points=2048,
            image_transform=transform,
        ),
    }


def generate_configs(space: Dict[str, List[float]]) -> Iterable[Dict[str, float]]:
    keys = list(space)
    for values in itertools.product(*(space[k] for k in keys)):
        yield dict(zip(keys, values))


def format_config_name(config: Dict[str, float]) -> str:
    return (
        f"bs{config['batch_size']}_lr{config['lr']}_temp{config['temperature']}"
        f"_wd{config['weight_decay']}_dim{config['embedding_dim']}_drop{config['dropout']}"
    )


def make_dataloaders(datasets, batch_size: int):
    return {
        "train": DataLoader(
            datasets["train"],
            batch_size=batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=True,
        ),
        "valid": DataLoader(
            datasets["valid"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=2,
            pin_memory=True,
        ),
        "test": DataLoader(
            datasets["test"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=2,
            pin_memory=True,
        ),
    }


def run_single_config(
    idx: int,
    total: int,
    config: Dict[str, float],
    datasets,
    device,
    num_epochs: int,
    save_test_loss: bool,
):
    config_name = format_config_name(config)
    print(f"\n[{idx}/{total}] Running config: {config_name}")

    dataloaders = make_dataloaders(datasets, int(config["batch_size"]))

    model = TriModalContrastiveModel(
        embedding_dim=int(config["embedding_dim"]),
        temperature=float(config["temperature"]),
        dropout=float(config["dropout"]),
    ).to(device)

    optimizer = optim.Adam(
        model.parameters(),
        lr=float(config["lr"]),
        weight_decay=float(config["weight_decay"]),
    )

    best_val_loss = float("inf")
    history = []
    ckpt_path = None

    for epoch in range(1, num_epochs + 1):
        train_loss = train_epoch(model, dataloaders["train"], optimizer, device, epoch)
        val_loss = evaluate_epoch(model, dataloaders["valid"], device, f"Val {epoch}")
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        print(
            f"Config {config_name} | Epoch {epoch}/{num_epochs} -> Train {train_loss:.4f} | Val {val_loss:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss

    test_loss = None
    if save_test_loss:
        test_loss = evaluate_epoch(model, dataloaders["test"], device, "Test")
        print(f"  -> Test loss {test_loss:.4f}")

    return {
        "config": config,
        "best_val_loss": best_val_loss,
        "history": history,
        "test_loss": test_loss,
    }


def main():
    args = parse_args()
    device = get_device()
    print(f"Using device: {device}")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    datasets = build_datasets(transform)

    args.results_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.results_dir / "results.json"

    all_results: List[Dict] = []

    if args.mode == "full":
        configs = list(generate_configs(SWEEP_SPACE))
        if args.limit is not None:
            configs = configs[: args.limit]
        total = len(configs)

        for idx, config in enumerate(configs, 1):
            # fill defaults for missing keys in formatting
            config.setdefault("embedding_dim", 128)
            config.setdefault("dropout", 0.25)
            config.setdefault("weight_decay", 1e-5)
            result = run_single_config(
                idx,
                total,
                config,
                datasets,
                device,
                args.num_epochs,
                args.save_test_loss,
            )
            all_results.append(result)

    else:  # phased mode
        # Phase 1: focused sweep over high-impact hyperparams
        phase1_configs = list(generate_configs(SWEEP_PHASE1))
        total1 = len(phase1_configs)
        phase1_results: List[Dict] = []

        for idx, base in enumerate(phase1_configs, 1):
            # fix less-important params
            config = dict(
                batch_size=int(base["batch_size"]),
                lr=float(base["lr"]),
                temperature=float(base["temperature"]),
                embedding_dim=128,
                dropout=0.25,
                weight_decay=1e-5,
            )
            res = run_single_config(idx, total1, config, datasets, device, args.num_epochs, args.save_test_loss)
            phase1_results.append(res)
            all_results.append(res)

        # pick top-k from Phase 1
        k = min(args.top_k, len(phase1_results))
        top_phase1 = sorted(phase1_results, key=lambda r: r["best_val_loss"])[:k]

        # Phase 2: regularization sweep around each top Phase-1 config
        reg_space = REG_SWEEP_SMALL if args.reg_small else REG_SWEEP
        phase2_results: List[Dict] = []

        for base_idx, base_res in enumerate(top_phase1, 1):
            base_cfg = base_res["config"]
            # generate reg configs
            reg_configs = list(generate_configs(reg_space))
            total2 = len(reg_configs)
            for jdx, reg in enumerate(reg_configs, 1):
                cfg = dict(
                    batch_size=int(base_cfg["batch_size"]),
                    lr=float(base_cfg["lr"]),
                    temperature=float(base_cfg["temperature"]),
                    embedding_dim=int(base_cfg.get("embedding_dim", 128)),
                    dropout=float(reg["dropout"]),
                    weight_decay=float(reg["weight_decay"]),
                )
                # idx numbering for display: combine base_idx and jdx
                display_idx = (base_idx - 1) * total2 + jdx
                res = run_single_config(display_idx, k * total2, cfg, datasets, device, args.num_epochs, args.save_test_loss)
                phase2_results.append(res)
                all_results.append(res)

        payload = {
            "phase": "phased",
            "phase1": phase1_results,
            "phase2": phase2_results,
        }
        results_path.write_text(json.dumps(payload, indent=2))

    # write overall top configs (across all runs)
    top_overall = sorted(all_results, key=lambda r: r["best_val_loss"])[:3]
    final_payload = {
        "all_results": all_results,
        "top_configs": top_overall,
    }
    results_path.write_text(json.dumps(final_payload, indent=2))

    print("\nSweep complete. Results stored in", results_path)


if __name__ == "__main__":
    main()
