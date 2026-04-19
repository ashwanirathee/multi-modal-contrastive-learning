"""Extract a few point-cloud samples from an H5 split for the web demo."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import h5py
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dump point clouds to JSON for the demo")
    parser.add_argument("--h5", type=Path, default=Path("test.h5"), help="Path to test H5 file")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("web/test-point-clouds.json"),
        help="Where to write the JSON file",
    )
    parser.add_argument("--num-samples", type=int, default=8, help="How many samples to export")
    parser.add_argument("--max-points", type=int, default=512, help="Points per sample to keep")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    return parser.parse_args()


def subsample(points: np.ndarray, max_points: int) -> np.ndarray:
    if points.shape[0] <= max_points:
        return points
    idx = np.random.choice(points.shape[0], max_points, replace=False)
    return points[idx]


def main() -> None:
    args = parse_args()
    if not args.h5.exists():
        raise FileNotFoundError(f"H5 file not found at {args.h5}")

    random.seed(args.seed)
    np.random.seed(args.seed)

    samples = []
    with h5py.File(args.h5, "r") as f:
        keys = sorted(f.keys(), key=lambda k: int(k))
        if not keys:
            raise RuntimeError("No groups found in H5 file")
        chosen = keys[: args.num_samples]
        for key in chosen:
            grp = f[key]
            pts = grp["points"][:]
            normals = grp.get("normals")
            if normals is not None:
                normals_arr = normals[:]
                if normals_arr.shape[0] != pts.shape[0]:
                    normals_arr = np.resize(normals_arr, (pts.shape[0], normals_arr.shape[1]))
                arr = np.concatenate([pts, normals_arr], axis=1)
            else:
                arr = pts
            if arr.shape[1] < 6:
                arr = np.pad(arr, ((0, 0), (0, 6 - arr.shape[1])), mode="constant")
            arr = subsample(arr, args.max_points)
            label = int(grp.attrs.get("label", -1))
            samples.append(
                {
                    "id": int(key),
                    "label": label,
                    "num_points": int(arr.shape[0]),
                    "coords": arr.astype(np.float32).tolist(),
                }
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(samples, f)
    print(f"Wrote {len(samples)} samples to {args.output}")


if __name__ == "__main__":
    main()
