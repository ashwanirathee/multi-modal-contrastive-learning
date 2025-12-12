"""Visualize MNIST point-cloud samples in a column-wise grid.

Each column displays the digit label, the padded 2D image, and a 3D scatter plot of its
point cloud extracted from an HDF5 dataset (e.g., train/valid/test .h5 files).
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Sequence

import h5py
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 - needed to register 3D proj


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot MNIST point-cloud samples.")
    parser.add_argument(
        "--h5-path",
        type=Path,
        default=Path("test.h5"),
        help="Path to the HDF5 file containing img/points/normals groups.",
    )
    parser.add_argument(
        "--indices",
        type=int,
        nargs="*",
        default=None,
        help="Explicit sample indices to visualize (default: first N samples).",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=6,
        help="Number of examples to show when --indices is not provided.",
    )
    parser.add_argument(
        "--max-points",
        type=int,
        default=5000,
        help="Maximum number of points to plot per sample (for speed).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the figure in an interactive window (default saves only).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("point_cloud_grid.jpg"),
        help="Where to save the rendered grid image.",
    )
    parser.add_argument(
        "--output-format",
        choices=["png", "jpg", "jpeg"],
        default=None,
        help="Force image format (overrides --output suffix if provided).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=120,
        help="Figure DPI for rasterization (lower means smaller files).",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=85,
        help="Initial JPEG quality (1-95); automatically reduced if needed.",
    )
    parser.add_argument(
        "--max-filesize-mb",
        type=float,
        default=1.0,
        help="Soft limit for saved file size in megabytes when using JPEG.",
    )
    return parser.parse_args()


def pick_indices(keys: Sequence[str], requested: Sequence[int] | None, num_samples: int) -> List[int]:
    total = len(keys)
    if total == 0:
        raise ValueError("No groups found in the HDF5 file.")

    if requested:
        for idx in requested:
            if idx < 0 or idx >= total:
                raise IndexError(f"Index {idx} outside dataset range [0, {total - 1}].")
        return list(requested)

    num = min(num_samples, total)
    return list(range(num))


def subsample_points(points: np.ndarray, max_points: int) -> np.ndarray:
    if points.shape[0] <= max_points:
        return points
    choice = np.random.choice(points.shape[0], max_points, replace=False)
    return points[choice]


def resolve_output_format(path: Path, explicit_fmt: str | None) -> tuple[Path, str]:
    fmt = explicit_fmt or path.suffix.lstrip(".").lower()
    if fmt not in {"png", "jpg", "jpeg"}:
        fmt = "jpg"
        path = path.with_suffix(".jpg")
    return path, fmt


def save_figure_with_limit(
    fig: plt.Figure,
    output_path: Path,
    fmt: str,
    dpi: int,
    jpeg_quality: int,
    max_filesize_mb: float | None,
) -> tuple[int, int | None]:
    target_bytes = int(max_filesize_mb * 1024 * 1024) if max_filesize_mb else None
    quality = max(1, min(95, jpeg_quality))

    def _pil_kwargs(current_quality: int) -> dict:
        if fmt not in {"jpg", "jpeg"}:
            return {}
        return {
            "quality": current_quality,
            "optimize": True,
            "progressive": True,
        }

    while True:
        fig.savefig(
            output_path,
            dpi=dpi,
            format=fmt,
            bbox_inches="tight",
            pad_inches=0.05,
            pil_kwargs=_pil_kwargs(quality),
        )
        size_bytes = output_path.stat().st_size
        if (
            fmt not in {"jpg", "jpeg"}
            or not target_bytes
            or size_bytes <= target_bytes
            or quality <= 35
        ):
            return size_bytes, (quality if fmt in {"jpg", "jpeg"} else None)
        quality = max(35, quality - 10)


def main() -> None:
    args = parse_args()

    if not args.h5_path.exists():
        raise FileNotFoundError(f"Could not find H5 file at {args.h5_path}")

    with h5py.File(args.h5_path, "r") as handle:
        keys = sorted(handle.keys(), key=lambda k: int(k))
        indices = pick_indices(keys, args.indices, args.num_samples)

        fig = plt.figure(figsize=(4 * len(indices), 10))
        gs = fig.add_gridspec(3, len(indices), height_ratios=[0.2, 1, 1.3])

        for col, idx in enumerate(indices):
            grp = handle[str(idx)]
            image = grp["img"][:]
            points = grp["points"][:]
            label = grp.attrs.get("label", "?")

            # Row 0: label text
            ax_label = fig.add_subplot(gs[0, col])
            ax_label.axis("off")
            ax_label.text(
                0.5,
                0.5,
                f"Digit: {label}\nIndex: {idx}",
                ha="center",
                va="center",
                fontsize=16,
                fontweight="bold",
            )

            # Row 1: 2D image
            ax_img = fig.add_subplot(gs[1, col])
            ax_img.imshow(image, cmap="gray")
            # ax_img.set_title("Padded Image")
            ax_img.axis("off")

            # Row 2: 3D scatter of point cloud
            ax_3d = fig.add_subplot(gs[2, col], projection="3d")
            pts_plot = subsample_points(points, args.max_points)
            ax_3d.scatter(pts_plot[:, 0], pts_plot[:, 1], pts_plot[:, 2], s=1)
            # ax_3d.set_title("Point Cloud")
            ax_3d.set_xlabel("X")
            ax_3d.set_ylabel("Y")
            ax_3d.set_zlabel("Z")
            ax_3d.view_init(elev=20, azim=60)

        # fig.suptitle("MNIST Point-Cloud Examples", fontsize=18, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.97])

        output_path, output_fmt = resolve_output_format(args.output, args.output_format)
        size_bytes, used_quality = save_figure_with_limit(
            fig,
            output_path,
            output_fmt,
            args.dpi,
            args.jpeg_quality,
            args.max_filesize_mb,
        )
        size_mb = size_bytes / (1024 * 1024)
        message = f"Saved grid to {output_path.resolve()} ({size_mb:.2f} MB, format={output_fmt.upper()})"
        if used_quality is not None:
            message += f" with JPEG quality {used_quality}"
        print(message)
        if (
            output_fmt in {"jpg", "jpeg"}
            and args.max_filesize_mb
            and size_bytes > args.max_filesize_mb * 1024 * 1024
        ):
            print(
                "Warning: Could not reach target filesize. Try lowering --dpi or --jpeg-quality for smaller images."
            )

        if args.show:
            plt.show()
        else:
            plt.close(fig)


if __name__ == "__main__":
    main()
