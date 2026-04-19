# datasets_pc.py
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import datasets, transforms
from utils import random_caption_for_label, text_to_ids

class MNISTDataset(Dataset):
    """
    Returns (image, point_cloud, label) where:
      - image: [1, 28, 28] (normalized)
      - point_cloud: [N_points, 6] (x, y, z, nx, ny, nz)
      - label: int in [0, 9]
    We assume HDF5 was created with groups "0", "1", ..., each having:
      - "points": [M, 3]
      - "normals": [M, 3]
      - attrs["label"]: int
    """

    def __init__(
        self,
        mnist_root="data",
        split="train",
        h5_path="train.h5",
        max_points=2048,
        image_transform=None,
    ):
        super().__init__()
        assert split in ["train", "valid", "test"]

        self.h5_path = h5_path
        self.max_points = max_points

        # Open once to get length, but we won't keep this handle
        with h5py.File(self.h5_path, "r") as f:
            self.length = len(f.keys())

        # Image dataset (we’ll align indices by position)
        if split == "train":
            self.mnist = datasets.MNIST(
                root=mnist_root,
                train=True,
                download=True,
                transform=image_transform,
            )
            # You used first N_TRAIN for train.h5
            assert self.length <= len(self.mnist), "H5 has more samples than MNIST!"
        elif split == "valid":
            # Your valid.h5 is built from the *tail* of train,
            # but we don't strictly need to match the original split as long as labels match.
            # To keep it simple, still use train=True and just rely on HDF5 labels.
            self.mnist = datasets.MNIST(
                root=mnist_root,
                train=True,
                download=True,
                transform=image_transform,
            )
            assert self.length <= len(self.mnist), "H5 has more samples than MNIST!"
        else:  # test
            self.mnist = datasets.MNIST(
                root=mnist_root,
                train=False,
                download=True,
                transform=image_transform,
            )
            assert self.length <= len(self.mnist), "H5 has more samples than MNIST test set!"

    def __len__(self):
        return self.length

    def _load_point_cloud(self, idx: int) -> np.ndarray:
        # Re-open HDF5 per __getitem__ to be safe with num_workers > 0
        with h5py.File(self.h5_path, "r") as f:
            grp = f[str(idx)]
            pts = grp["points"][:]    # [M, 3]
            normals = grp["normals"][:]  # [M, 3]
            pc = np.concatenate([pts, normals], axis=-1).astype(np.float32)  # [M, 6]

        # Subsample / pad to fixed number of points
        M = pc.shape[0]
        if self.max_points is not None:
            if M >= self.max_points:
                choice = np.random.choice(M, self.max_points, replace=False)
            else:
                choice = np.random.choice(M, self.max_points, replace=True)
            pc = pc[choice]

        return pc  # [max_points, 6]

    def __getitem__(self, idx):
        # Image + label from MNIST
        img, label = self.mnist[idx]  # img: [1,28,28], label: int

        # Point cloud from HDF5
        pc = self._load_point_cloud(idx)  # [N, 6]
        pc = torch.from_numpy(pc)         # float32

        # --- NEW: random caption for this label ---
        caption = random_caption_for_label(int(label))
        text_ids = text_to_ids(caption)               # [L]
        text_ids = torch.from_numpy(text_ids)         # LongTensor

        return img, pc, int(label), text_ids