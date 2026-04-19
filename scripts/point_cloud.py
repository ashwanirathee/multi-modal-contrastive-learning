import h5py
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # needed for 3D

# Path to your file (change if you used a different path)
H5_PATH = "test.h5"

# Open file and inspect one sample
with h5py.File(H5_PATH, "r") as f:
    print("Number of samples:", len(f.keys()))
    
    # pick an index (0, 1, 2, ...)
    idx = 0
    grp = f[str(idx)]
    
    img = grp["img"][:]         # (30, 30) padded image
    points = grp["points"][:]   # (N, 3)
    normals = grp["normals"][:] # (N, 3)
    label = grp.attrs["label"]
    
    print("Label:", label, "points:", points.shape[0])
    
    plt.figure(figsize=(3, 3))
    plt.imshow(img, cmap="gray")
    plt.title(f"Label: {label}")
    plt.axis("off")
    plt.show()

    # Optional subsampling for plotting
    N_PLOT = 5000
    if points.shape[0] > N_PLOT:
        idxs = np.random.choice(points.shape[0], N_PLOT, replace=False)
        pts_plot = points[idxs]
    else:
        pts_plot = points

    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(pts_plot[:, 0], pts_plot[:, 1], pts_plot[:, 2], s=1)

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title(f"3D point cloud (label {label})")

    # Adjust view a bit
    ax.view_init(elev=20, azim=60)

    plt.show()

    # break
