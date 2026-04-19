# train_trimodal.py
import os
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms

from model import TriModalContrastiveModel
from dataset import MNISTDataset

def train_epoch(model, train_loader, optimizer, device, epoch):
    model.train()
    total_loss = 0.0

    progress_bar = tqdm(train_loader, desc=f"Epoch {epoch}")

    for images, point_clouds, labels, text_ids in progress_bar:
        images = images.to(device)               # [B, 1, 28, 28]
        point_clouds = point_clouds.to(device)   # [B, N, 6]
        text_ids = text_ids.to(device)
        labels = labels.to(device)               # [B]

        optimizer.zero_grad()
        z_img, z_txt, z_pc = model(images, text_ids, point_clouds)
        loss = model.contrastive_loss(z_img, z_txt, z_pc)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        progress_bar.set_postfix({"loss": loss.item()})

    return total_loss / len(train_loader)


def evaluate_epoch(model, data_loader, device, epoch):
    model.eval()
    total_loss = 0.0

    desc = f"Val {epoch}" if epoch is not None else "Validation"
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
            progress_bar.set_postfix({"val_loss": loss.item()})

    return total_loss / len(data_loader)


def extract_embeddings(model, data_loader, device):
    model.eval()
    all_img, all_txt, all_pc, all_labels = [], [], [], []

    with torch.no_grad():
        for images, point_clouds, labels, text_ids in tqdm(data_loader, desc="Extracting embeddings"):
            images = images.to(device)
            point_clouds = point_clouds.to(device)
            text_ids = text_ids.to(device)

            z_img, z_txt, z_pc = model(images, text_ids, point_clouds)
            
            all_img.append(z_img.cpu().numpy())
            all_txt.append(z_txt.cpu().numpy())
            all_pc.append(z_pc.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    return (
        np.vstack(all_img),
        np.vstack(all_txt),
        np.vstack(all_pc),
        np.concatenate(all_labels),
    )


def main():
    # Hyperparameters
    batch_size = 128
    embedding_dim = 64
    learning_rate = 1e-4
    num_epochs = 20
    temperature = 0.05
    dropout = 0.25
    weight_decay = 0.0001

    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print(f"Using device: {device}")

    # Image transforms
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    # Datasets
    train_dataset = MNISTDataset(
        mnist_root="../data",
        split="train",
        h5_path="train.h5",
        max_points=2048,
        image_transform=transform,
    )

    valid_dataset = MNISTDataset(
        mnist_root="../data",
        split="valid",
        h5_path="valid.h5",
        max_points=2048,
        image_transform=transform,
    )

    test_dataset = MNISTDataset(
        mnist_root="../data",
        split="test",
        h5_path="test.h5",
        max_points=2048,
        image_transform=transform,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,  
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    # Model
    model = TriModalContrastiveModel(
        embedding_dim=embedding_dim,
        temperature=temperature,
        dropout=dropout,
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    os.makedirs("models", exist_ok=True)
    ckpt_path = "models/contrastive_model.pth"

    best_val_loss = float("inf")

    # Train
    print(f"\nStarting tri-modal training for {num_epochs} epochs...\n")
    for epoch in range(1, num_epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, device, epoch)
        val_loss = evaluate_epoch(model, valid_loader, device, epoch)
        print(
            f"Epoch {epoch}/{num_epochs} - Train Loss: {train_loss:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "embedding_dim": embedding_dim,
                    "temperature": temperature,
                    "best_val_loss": best_val_loss,
                    "epoch": epoch,
                },
                ckpt_path,
            )
            print(
                f"Saved new best checkpoint to {ckpt_path} (val loss {best_val_loss:.4f})."
            )

    # Extract embeddings
    print("\nExtracting embeddings from test set...")
    img_emb, txt_emb, pc_emb, labels = extract_embeddings(model, test_loader, device)

    np.savez(
        "models/embeddings.npz",
        image_embeddings=img_emb,
        text_embeddings=txt_emb,
        point_embeddings=pc_emb,
        labels=labels,
    )
    print("Embeddings saved to models/embeddings.npz")
    print("\nTri-modal training complete!")

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "embedding_dim": embedding_dim,
            "temperature": temperature,
            "best_val_loss": best_val_loss,
            "epoch": num_epochs,
        },
        ckpt_path,
    )

if __name__ == "__main__":
    main()
