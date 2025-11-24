import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation

import torch
from torch.utils.data import ConcatDataset
from torchvision import datasets, transforms

import trimesh
from trimesh.voxel import ops as voxel_ops


def load_mnist_and_compute_means(mnist_root: Path, split: str):
    """
    Load MNIST (train / test / both) and compute the mean image per digit (0-9).
    Returns a dict: digit -> (H, W) float32 array in [0, 1].
    """
    transform = transforms.ToTensor()

    datasets_list = []
    if split in ("train", "train+test"):
        train_ds = datasets.MNIST(
            root=str(mnist_root),
            train=True,
            download=True,
            transform=transform,
        )
        datasets_list.append(train_ds)

    if split in ("test", "train+test"):
        test_ds = datasets.MNIST(
            root=str(mnist_root),
            train=False,
            download=True,
            transform=transform,
        )
        datasets_list.append(test_ds)

    if len(datasets_list) == 0:
        raise ValueError("No MNIST splits selected.")
    elif len(datasets_list) == 1:
        combined = datasets_list[0]
    else:
        combined = ConcatDataset(datasets_list)

    images_by_digit = {d: [] for d in range(10)}

    print("Accumulating MNIST images by digit...")
    for img, label in combined:
        # img: (1, 28, 28) in [0,1]
        images_by_digit[int(label)].append(img.squeeze(0).numpy())

    mean_images = {}
    for d in range(10):
        stack = np.stack(images_by_digit[d], axis=0)  # (N_d, 28, 28)
        mean_img = stack.mean(axis=0).astype(np.float32)  # (28, 28)
        mean_images[d] = mean_img

    return mean_images


def image_to_voxel_matrix(
    mean_image: np.ndarray,
    threshold: float = 0.25,
    depth: int = 8,
    dilation_iters: int = 1,
) -> np.ndarray:
    """
    Convert a 2D mean image (28x28) into a 3D occupancy matrix (H, W, D) of bools.

    Steps:
    - Threshold to get a binary mask
    - Optional binary dilation to thicken strokes
    - Repeat along z-axis to extrude into a volume
    """
    if mean_image.ndim != 2:
        raise ValueError(f"Expected 2D mean image, got shape {mean_image.shape}")

    # Threshold in [0, 1]
    mask = mean_image > threshold

    if dilation_iters > 0:
        mask = binary_dilation(mask, iterations=dilation_iters)

    # Extrude into 3D
    voxel_matrix = np.repeat(mask[:, :, None], depth, axis=2)  # (H, W, depth)
    voxel_matrix = voxel_matrix.astype(bool)

    return voxel_matrix


def voxel_matrix_to_mesh(matrix: np.ndarray, pitch: float = 1.0) -> trimesh.Trimesh:
    """
    Convert a boolean voxel occupancy matrix (H, W, D) into a triangular mesh
    using marching cubes via trimesh.voxel.ops.matrix_to_marching_cubes.
    """
    if matrix.ndim != 3:
        raise ValueError(f"Expected 3D voxel matrix, got shape {matrix.shape}")

    # matrix_to_marching_cubes expects (n, m, p) bool and returns a Trimesh
    mesh = voxel_ops.matrix_to_marching_cubes(matrix, pitch=pitch)

    # Center mesh at origin
    mesh.apply_translation(-mesh.centroid)

    # Normalize scale so the largest extent is ~1.0
    max_extent = float(np.max(mesh.extents))
    if max_extent > 0:
        mesh.apply_scale(1.0 / max_extent)

    return mesh


def main():
    parser = argparse.ArgumentParser(
        description="Generate 3D mesh prototypes for MNIST digits using voxelization."
    )
    parser.add_argument(
        "--mnist_root",
        type=str,
        default="../data",
        help="Root directory where torchvision MNIST is/will be stored.",
    )
    parser.add_argument(
        "--out_root",
        type=str,
        default="../data/mesh_mnist",
        help="Output directory for mesh files.",
    )
    parser.add_argument(
        "--split",
        type=str,
        choices=["train", "test", "train+test"],
        default="train+test",
        help="Which MNIST split(s) to use when computing the mean digit images.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.25,
        help="Intensity threshold on mean MNIST image to mark voxels as filled.",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=8,
        help="Depth (number of voxels along z-axis) for extruded digit.",
    )
    parser.add_argument(
        "--dilation_iters",
        type=int,
        default=1,
        help="Number of binary dilation iterations to thicken strokes.",
    )
    parser.add_argument(
        "--pitch",
        type=float,
        default=1.0,
        help="Voxel pitch (size of each voxel cube) passed to marching cubes.",
    )
    parser.add_argument(
        "--filetype",
        type=str,
        default="ply",
        help="Mesh file format for export (e.g. 'ply', 'obj', 'stl').",
    )
    args = parser.parse_args()

    mnist_root = Path(args.mnist_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"Using MNIST root: {mnist_root.resolve()}")
    print(f"Saving meshes to: {out_root.resolve()}")

    mean_images = load_mnist_and_compute_means(mnist_root, split=args.split)

    for digit in range(10):
        print(f"Processing digit {digit}...")

        mean_img = mean_images[digit]  # (28, 28)
        voxel_matrix = image_to_voxel_matrix(
            mean_img,
            threshold=args.threshold,
            depth=args.depth,
            dilation_iters=args.dilation_iters,
        )

        mesh = voxel_matrix_to_mesh(voxel_matrix, pitch=args.pitch)

        mesh_path = out_root / f"digit_{digit}.{args.filetype}"
        mesh.export(str(mesh_path))

        # Save the mean image as a numpy array for debugging / visualization
        mean_img_path = out_root / f"digit_{digit}_mean_image.npy"
        np.save(mean_img_path, mean_img)

        print(f"  Saved mesh to {mesh_path.name}")
        print(f"  Saved mean image to {mean_img_path.name}")

    print("Done. Mesh dataset ready.")


if __name__ == "__main__":
    main()
