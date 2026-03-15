import argparse
import random
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

import torch
from torch.utils.data import ConcatDataset
from torchvision import datasets, transforms

import trimesh
from trimesh.voxel import ops as voxel_ops


def load_mnist_grouped_by_digit(mnist_root: Path, split: str):
    """
    Load MNIST (train / test / both) and group images by digit.
    Returns:
        images_by_digit: dict[digit] -> list of (H, W) float32 arrays in [0, 1]
        mean_images: dict[digit] -> mean image (H, W) float32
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
        stack = np.stack(images_by_digit[d], axis=0)  # (N_d, H, W)
        mean_img = stack.mean(axis=0).astype(np.float32)
        mean_images[d] = mean_img

    return images_by_digit, mean_images


def image_to_voxel_matrix(
    image: np.ndarray,
    threshold: float = 0.25,
    depth: int = 8,
    dilation_iters: int = 1,
    out_height: int = 32,
    out_width: int = 32,
) -> np.ndarray:
    """
    Convert a 2D MNIST image into a 3D occupancy matrix (H, W, D) of bools.

    Steps:
    - Threshold to get a binary mask
    - Optional binary dilation to thicken strokes
    - Resize mask to (out_height, out_width)
    - Extrude along z-axis (depth)
    """
    if image.ndim != 2:
        raise ValueError(f"Expected 2D image, got shape {image.shape}")

    # Threshold in [0, 1]
    mask = image > threshold

    # Thicken strokes slightly (without going crazy to preserve holes)
    if dilation_iters > 0:
        mask = ndi.binary_dilation(mask, iterations=dilation_iters)

    # Resize to target resolution (H, W)
    h, w = mask.shape
    if out_height is not None and out_width is not None:
        scale_h = out_height / float(h)
        scale_w = out_width / float(w)
        if scale_h != 1.0 or scale_w != 1.0:
            mask_resized = ndi.zoom(
                mask.astype(np.float32),
                zoom=(scale_h, scale_w),
                order=1,
            )
            mask = mask_resized > 0.5

    # Extrude into 3D (H, W, depth)
    voxel_matrix = np.repeat(mask[:, :, None], depth, axis=2)
    voxel_matrix = voxel_matrix.astype(bool)

    return voxel_matrix


def augment_voxel_matrix(
    voxel_matrix: np.ndarray,
    max_xy_shift: int = 2,
    enable_rotation: bool = True,
) -> np.ndarray:
    """
    Apply simple stochastic augmentations in voxel space:
    - random thickness via dilation / erosion
    - random XY translation (roll)
    - optional small in-plane rotation around z-axis
    """
    vox = voxel_matrix.copy()

    # Thickness variation (dilation / erosion)
    if np.random.rand() < 0.6:
        iters = np.random.randint(1, 3)
        vox = ndi.binary_dilation(vox, iterations=iters)
    if np.random.rand() < 0.3:
        vox = ndi.binary_erosion(vox, iterations=1)

    # Random XY shifts (small roll)
    if max_xy_shift > 0:
        shift_x = np.random.randint(-max_xy_shift, max_xy_shift + 1)
        shift_y = np.random.randint(-max_xy_shift, max_xy_shift + 1)
        vox = np.roll(vox, shift_x, axis=0)
        vox = np.roll(vox, shift_y, axis=1)

    # Optional in-plane rotation (around z-axis)
    if enable_rotation and np.random.rand() < 0.5:
        angle = np.random.uniform(-15.0, 15.0)  # degrees
        h, w, d = vox.shape
        rotated_slices = []
        for z in range(d):
            slice_img = vox[:, :, z].astype(np.float32)
            rotated = ndi.rotate(
                slice_img,
                angle=angle,
                reshape=False,
                order=1,
                mode="nearest",
            )
            rotated_slices.append(rotated > 0.5)
        vox = np.stack(rotated_slices, axis=2)

    return vox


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
        description=(
            "Generate 3D mesh samples for MNIST digits using voxelization + simple augmentations."
        )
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
        help="Which MNIST split(s) to use when sampling images.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.25,
        help="Intensity threshold on MNIST images to mark voxels as filled.",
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
        help="Number of binary dilation iterations to thicken strokes (2D).",
    )
    parser.add_argument(
        "--out_height",
        type=int,
        default=32,
        help="Output voxel grid height (H).",
    )
    parser.add_argument(
        "--out_width",
        type=int,
        default=32,
        help="Output voxel grid width (W).",
    )
    parser.add_argument(
        "--num_samples_per_digit",
        type=int,
        default=50,
        help="Number of random mesh samples to generate per digit.",
    )
    parser.add_argument(
        "--pitch",
        type=float,
        default=1.0,
        help="Voxel pitch (size of each voxel cube) passed to marching cubes.",
    )
    parser.add_argument(
        "--max_xy_shift",
        type=int,
        default=2,
        help="Maximum random voxel shift (in pixels) along x/y for augmentation.",
    )
    parser.add_argument(
        "--no_rotation",
        action="store_true",
        help="Disable random in-plane rotations of voxel grids.",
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
    print(
        f"Target voxel resolution: H={args.out_height}, W={args.out_width}, depth={args.depth}"
    )
    print(f"Generating {args.num_samples_per_digit} meshes per digit")

    images_by_digit, mean_images = load_mnist_grouped_by_digit(
        mnist_root, split=args.split
    )

    enable_rotation = not args.no_rotation

    for digit in range(10):
        print(f"\n=== Digit {digit} ===")
        digit_images = images_by_digit[digit]
        n_available = len(digit_images)
        print(f"  Available MNIST images for digit {digit}: {n_available}")

        # Save mean image once for reference / debugging
        mean_img = mean_images[digit]
        mean_img_path = out_root / f"digit_{digit}_mean_image.npy"
        np.save(mean_img_path, mean_img)
        print(f"  Saved mean image to {mean_img_path.name}")

        for sample_idx in range(args.num_samples_per_digit):
            # Sample a random MNIST instance for this digit
            base_img = random.choice(digit_images)  # (H, W) in [0, 1]

            # 2D → 3D voxel grid
            voxel_matrix = image_to_voxel_matrix(
                base_img,
                threshold=args.threshold,
                depth=args.depth,
                dilation_iters=args.dilation_iters,
                out_height=args.out_height,
                out_width=args.out_width,
            )

            # Apply simple voxel augmentations
            voxel_matrix = augment_voxel_matrix(
                voxel_matrix,
                max_xy_shift=args.max_xy_shift,
                enable_rotation=enable_rotation,
            )

            # Convert to mesh
            mesh = voxel_matrix_to_mesh(voxel_matrix, pitch=args.pitch)

            mesh_path = out_root / f"digit_{digit}_{sample_idx:03d}.{args.filetype}"
            mesh.export(str(mesh_path))
            print(f"  Saved mesh sample {sample_idx:03d} to {mesh_path.name}")

    print("\nDone. Mesh dataset with augmentations is ready.")


if __name__ == "__main__":
    main()
