# eval_zero_shot.py
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from model import TriModalContrastiveModel
from datasets_pc import MNISTPointCloudDataset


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
        for images, point_clouds, labels in loader:
            images = images.to(device)
            point_clouds = point_clouds.to(device)
            labels = labels.to(device)  # [B]

            z_img, z_txt, z_pc = model(images, labels, point_clouds)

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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # ---------- 1) Load model checkpoint ----------
    ckpt_path = "../models/trimodal_contrastive_model.pth"
    ckpt = torch.load(ckpt_path, map_location=device)

    embedding_dim = ckpt["embedding_dim"]
    temperature = ckpt["temperature"]

    model = TriModalContrastiveModel(
        embedding_dim=embedding_dim,
        temperature=temperature,
    ).to(device)

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print("Loaded model from", ckpt_path)

    # ---------- 2) Build test dataloader ----------
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    test_dataset = MNISTPointCloudDataset(
        mnist_root="../data",
        split="test",
        h5_path="test.h5",
        max_points=2048,
        image_transform=transform,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=256,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    # ---------- 3) Build class text embeddings ----------
    # Class IDs 0..9; we reuse the text encoder directly
    with torch.no_grad():
        class_ids = torch.arange(10, device=device)  # [10]
        z_txt_cls = model.text_encoder(class_ids)    # [10, D], already L2-normalized

    # ---------- 4) Compute zero-shot metrics ----------
    topk = (1, 3, 5)

    img2txt = zero_shot_topk(model, test_loader, device, z_txt_cls, mode="image", topk=topk)
    pc2txt  = zero_shot_topk(model, test_loader, device, z_txt_cls, mode="point", topk=topk)

    print("\nZero-shot Image → Text:", img2txt)
    print("Zero-shot Point → Text:", pc2txt)

    # ---------- 5) Print a Markdown table ----------
    print("\nMarkdown table:")
    print("| Modality     | Top1 | Top3 | Top5 |")
    print("|-------------|-----:|-----:|-----:|")
    print(f"| Image → Text | {img2txt[1]:5.2f} | {img2txt[3]:5.2f} | {img2txt[5]:5.2f} |")
    print(f"| Point → Text | {pc2txt[1]:5.2f} | {pc2txt[3]:5.2f} | {pc2txt[5]:5.2f} |")

    # ---------- 6) (Optional) Print LaTeX table row ----------
    print("\nLaTeX snippet:")
    print(
        "Image→Text & "
        f"{img2txt[1]:.2f} & {img2txt[3]:.2f} & {img2txt[5]:.2f} \\\\"
    )
    print(
        "Point→Text & "
        f"{pc2txt[1]:.2f} & {pc2txt[3]:.2f} & {pc2txt[5]:.2f} \\\\"
    )


if __name__ == "__main__":
    main()
