# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class ImageEncoder(nn.Module):
    """CNN-based encoder for MNIST images"""
    def __init__(self, embedding_dim=128):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.25)

        # After 3 pooling layers: 28x28 -> 14x14 -> 7x7 -> 3x3
        self.fc1 = nn.Linear(128 * 3 * 3, 256)
        self.fc2 = nn.Linear(256, embedding_dim)

    def forward(self, x):
        # x: [B, 1, 28, 28]
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = self.dropout(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return F.normalize(x, dim=1)


class TextEncoder(nn.Module):
    """Simple encoder for text representations of digits."""
    def __init__(self, vocab_size=10, embedding_dim=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 64)
        self.fc1 = nn.Linear(64, 128)
        self.fc2 = nn.Linear(128, embedding_dim)

    def forward(self, x):
        """
        x: [B] int labels 0–9, we treat them as word indices.
        """
        x = self.embedding(x)       # [B, 64]
        x = F.relu(self.fc1(x))     # [B, 128]
        x = self.fc2(x)             # [B, D]
        return F.normalize(x, dim=1)


class PointCloudEncoder(nn.Module):
    """
    Very simple PointNet-style encoder for point clouds.
    Input: [B, N, 6] (coords + normals)
    Output: [B, D]
    """
    def __init__(self, in_dim=6, embedding_dim=128, hidden_dim=128):
        super().__init__()
        self.mlp1 = nn.Linear(in_dim, 64)
        self.mlp2 = nn.Linear(64, 128)
        self.mlp3 = nn.Linear(128, hidden_dim)
        self.fc = nn.Linear(hidden_dim, embedding_dim)

    def forward(self, pc):
        """
        pc: [B, N, 6]
        """
        x = F.relu(self.mlp1(pc))
        x = F.relu(self.mlp2(x))
        x = F.relu(self.mlp3(x))  # [B, N, H]
        # Global max pool over points
        x = x.max(dim=1).values    # [B, H]
        x = self.fc(x)             # [B, D]
        return F.normalize(x, dim=1)


class TriModalContrastiveModel(nn.Module):
    """
    Image–Text–PointCloud contrastive model.
    """
    def __init__(self, embedding_dim=128, temperature=0.07):
        super().__init__()
        self.image_encoder = ImageEncoder(embedding_dim)
        self.text_encoder = TextEncoder(vocab_size=10, embedding_dim=embedding_dim)
        self.pc_encoder = PointCloudEncoder(in_dim=6, embedding_dim=embedding_dim)
        self.temperature = temperature

    def forward(self, images, labels, point_clouds):
        """
        images: [B, 1, 28, 28]
        labels: [B] int
        point_clouds: [B, N, 6]
        """
        z_img = self.image_encoder(images)
        z_txt = self.text_encoder(labels)
        z_pc  = self.pc_encoder(point_clouds)
        return z_img, z_txt, z_pc

    def _bidir_nce(self, z_a, z_b):
        """
        Symmetric InfoNCE between two modalities.
        z_a, z_b: [B, D]
        """
        B = z_a.size(0)
        logits = (z_a @ z_b.T) / self.temperature  # [B, B]
        labels = torch.arange(B, device=z_a.device)

        loss_ab = F.cross_entropy(logits, labels)
        loss_ba = F.cross_entropy(logits.T, labels)
        return 0.5 * (loss_ab + loss_ba)

    def contrastive_loss(self, z_img, z_txt, z_pc):
        """
        Tri-modal loss: average pairwise InfoNCE:
          - image <-> text
          - image <-> point cloud
          - text  <-> point cloud
        """
        loss_it = self._bidir_nce(z_img, z_txt)
        loss_ip = self._bidir_nce(z_img, z_pc)
        loss_tp = self._bidir_nce(z_txt, z_pc)
        return (loss_it + loss_ip + loss_tp) / 3.0
