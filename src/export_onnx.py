"""Export the trained tri-modal contrastive model to ONNX.

The script loads a PyTorch checkpoint, reconstructs the model, and exports it
with dummy inputs so it can be consumed by ONNX Runtime / web demos.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from model import TriModalContrastiveModel


DEFAULT_SEQ_LEN = 12
DEFAULT_MAX_POINTS = 2048
DEFAULT_OPSET = 17


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export contrastive model to ONNX")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("models/contrastive_model.pth"),
        help="Path to the trained PyTorch checkpoint.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/contrastive_model.onnx"),
        help="Destination ONNX file path.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Dummy batch size to use during export (controls dynamic axis).",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=DEFAULT_SEQ_LEN,
        help="Caption token length used for the text encoder input.",
    )
    parser.add_argument(
        "--max-points",
        type=int,
        default=DEFAULT_MAX_POINTS,
        help="Number of points per point cloud input.",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=None,
        help="Override dropout probability if it is not stored inside the checkpoint.",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=DEFAULT_OPSET,
        help="ONNX opset version to target.",
    )
    return parser.parse_args()


def load_model(ckpt_path: Path, dropout_override: float | None) -> tuple[TriModalContrastiveModel, dict]:
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}")

    device = torch.device("cpu")
    checkpoint = torch.load(ckpt_path, map_location=device)

    embedding_dim = int(checkpoint.get("embedding_dim", 128))
    temperature = float(checkpoint.get("temperature", 0.07))
    dropout = (
        float(dropout_override)
        if dropout_override is not None
        else float(checkpoint.get("dropout", 0.25))
    )

    model = TriModalContrastiveModel(
        embedding_dim=embedding_dim,
        temperature=temperature,
        dropout=dropout,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    metadata = {
        "embedding_dim": embedding_dim,
        "temperature": temperature,
        "dropout": dropout,
        "epoch": checkpoint.get("epoch"),
        "best_val_loss": checkpoint.get("best_val_loss"),
    }
    return model, metadata


def main() -> None:
    args = parse_args()

    model, meta = load_model(args.checkpoint, args.dropout)

    batch_size = args.batch_size
    seq_len = args.seq_len
    max_points = args.max_points

    dummy_images = torch.randn(batch_size, 1, 28, 28)
    dummy_text = torch.zeros(batch_size, seq_len, dtype=torch.long)
    dummy_points = torch.randn(batch_size, max_points, 6)

    input_names = ["images", "text_ids", "point_clouds"]
    output_names = ["image_embeddings", "text_embeddings", "point_embeddings"]
    dynamic_axes = {
        "images": {0: "batch"},
        "text_ids": {0: "batch"},
        "point_clouds": {0: "batch", 1: "num_points"},
        "image_embeddings": {0: "batch"},
        "text_embeddings": {0: "batch"},
        "point_embeddings": {0: "batch"},
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        (dummy_images, dummy_text, dummy_points),
        args.output,
        input_names=input_names,
        output_names=output_names,
        opset_version=args.opset,
        dynamic_axes=dynamic_axes,
    )

    print(f"Exported ONNX model to {args.output.resolve()}")
    print("Metadata:")
    for key, value in meta.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
