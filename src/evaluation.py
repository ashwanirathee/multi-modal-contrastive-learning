# eval_zero_shot.py
import argparse
from typing import Iterable, Sequence

import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from dataset import MNISTDataset
from model import TriModalContrastiveModel
from utils import ID_TO_WORD, text_to_ids


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Zero-shot top-K evaluation for the tri-modal model.")
    parser.add_argument(
        "--ckpt",
        type=str,
        default="models/contrastive_model.pth",
        help="Path to the trained checkpoint saved by train.py.",
    )
    parser.add_argument("--mnist-root", type=str, default="../data", help="MNIST root directory.")
    parser.add_argument("--h5-path", type=str, default="test.h5", help="Point-cloud HDF5 file for evaluation.")
    parser.add_argument("--batch-size", type=int, default=256, help="Evaluation batch size.")
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader workers.")
    parser.add_argument("--max-points", type=int, default=2048, help="Points sampled per cloud (matches training).")
    parser.add_argument(
        "--topk",
        type=int,
        nargs="+",
        default=(1, 3, 5),
        help="Top-K values to report (e.g., --topk 1 3 5).",
    )
    parser.add_argument(
        "--modalities",
        nargs="+",
        default=("image", "point"),
        choices=("image", "point"),
        help="Modalities to evaluate vs. text embeddings.",
    )
    return parser.parse_args()


def build_class_text_embeddings(model, device) -> torch.Tensor:
    """Create deterministic textual prototypes (one per digit) and encode them."""

    prompts = [f"this is the digit {word}" for word in ID_TO_WORD]
    tokens = torch.stack([
        torch.from_numpy(text_to_ids(sentence)).long() for sentence in prompts
    ]).to(device)

    with torch.no_grad():
        z_txt_cls = model.text_encoder(tokens)
    return z_txt_cls  # [10, D]

# a photo of the handwritten digit 

def zero_shot_topk(model, loader, device, z_txt_cls, mode="image", topk=(1, 3, 5)):
    """
    mode: "image" or "point"
    z_txt_cls: [C, D] class embeddings (C=10)
    Returns dict: {1: top1_acc, 3: top3_acc, 5: top5_acc}
    """
    model.eval()
    z_txt_cls = z_txt_cls.to(device)  # [C, D]
    num_classes = z_txt_cls.size(0)

    all_correct_counts = {k: 0 for k in topk}
    total = 0

    with torch.no_grad():
        for images, point_clouds, labels, text_ids in loader:
            images = images.to(device)
            point_clouds = point_clouds.to(device)
            labels = labels.to(device)  # [B]
            text_ids = text_ids.to(device)

            z_img, z_txt, z_pc = model(images, text_ids, point_clouds)

            if mode == "image":
                queries = z_img  # [B, D]
            elif mode == "point":
                queries = z_pc  # [B, D]
            else:
                raise ValueError(f"Unknown mode: {mode}")

            # logits: [B, C]
            logits = queries @ z_txt_cls.T
            maxk = max(topk)
            _, pred = logits.topk(maxk, dim=1)  # [B, maxk]

            # compare to ground-truth digit labels
            # labels are ints 0..9
            for k in topk:
                correct_k = (pred[:, :k] == labels.unsqueeze(1)).any(dim=1)
                all_correct_counts[k] += correct_k.sum().item()

            total += labels.size(0)

    # compute accuracy in %
    res = {k: 100.0 * all_correct_counts[k] / total for k in topk}
    return res


def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # ---------- 1) Load model checkpoint ----------
    ckpt = torch.load(args.ckpt, map_location=device)
    embedding_dim = ckpt["embedding_dim"]
    temperature = ckpt["temperature"]
    dropout = ckpt.get("dropout", 0.25)

    model = TriModalContrastiveModel(
        embedding_dim=embedding_dim,
        temperature=temperature,
        dropout=dropout,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print("Loaded model from", args.ckpt)

    # ---------- 2) Build test dataloader ----------
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    test_dataset = MNISTDataset(
        mnist_root=args.mnist_root,
        split="test",
        h5_path=args.h5_path,
        max_points=args.max_points,
        image_transform=transform,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    # ---------- 3) Build class text embeddings ----------
    z_txt_cls = build_class_text_embeddings(model, device)

    # ---------- 4) Compute zero-shot metrics ----------
    topk = tuple(sorted(set(int(k) for k in args.topk)))
    results = {}

    for modality in args.modalities:
        res = zero_shot_topk(model, test_loader, device, z_txt_cls, mode=modality, topk=topk)
        results[modality] = res
        print(f"\nZero-shot {modality.title()} → Text: {res}")

    # ---------- 5) Print a Markdown table ----------
    header = "| Modality     | " + " | ".join(f"Top{k}" for k in topk) + " |"
    divider = "|" + "-------------|" + "|".join(["-----:"] * len(topk)) + "|"
    print("\nMarkdown table:")
    print(header)
    print(divider)
    for modality in args.modalities:
        row = " | ".join(f"{results[modality][k]:5.2f}" for k in topk)
        print(f"| {modality.title():<11} | {row} |")

    # ---------- 6) (Optional) Print LaTeX table rows ----------
    print("\nLaTeX snippet:")
    for modality in args.modalities:
        vals = " & ".join(f"{results[modality][k]:.2f}" for k in topk)
        print(f"{modality.title()}→Text & {vals} \\")


if __name__ == "__main__":
    main()
