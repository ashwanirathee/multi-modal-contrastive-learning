import os
import math
import h5py
import numpy as np

try:
    from tqdm import trange
except ImportError:
    trange = range

from torchvision import datasets

# ----------------------------------------------------------------------
# VOXEL GEOMETRY (same as your code, just made numpy-happy)
# ----------------------------------------------------------------------
MIN_X, MAX_X = (-0.5, 0.5)
MIN_Y, MAX_Y = (-0.5, 0.5)
MIN_Z, MAX_Z = (-3, 3)

N_X = 5
N_Y = 5
N_Z = 30

# front and back faces (z fixed)
front = np.array(np.meshgrid(
    np.linspace(MIN_X, MAX_X, N_X),
    np.linspace(MIN_Y, MAX_Y, N_Y),
    MAX_Z
)).T.reshape(-1, 3)
front = np.concatenate((front, np.tile([[1, 0, 0]], (len(front), 1))), axis=1)

back = np.array(np.meshgrid(
    np.linspace(MIN_X, MAX_X, N_X),
    np.linspace(MIN_Y, MAX_Y, N_Y),
    MIN_Z
)).T.reshape(-1, 3)
back = np.concatenate((back, np.tile([[-1, 0, 0]], (len(back), 1))), axis=1)

# top and bottom faces (x fixed)
top = np.array(np.meshgrid(
    MIN_X,
    np.linspace(MIN_Y, MAX_Y, N_Y),
    np.linspace(MIN_Z, MAX_Z, N_Z)
)).T.reshape(-1, 3)
top = np.concatenate((top, np.tile([[0, 0, 1]], (len(top), 1))), axis=1)

bottom = np.array(np.meshgrid(
    MAX_X,
    np.linspace(MIN_Y, MAX_Y, N_Y),
    np.linspace(MIN_Z, MAX_Z, N_Z)
)).T.reshape(-1, 3)
bottom = np.concatenate((bottom, np.tile([[0, 0, -1]], (len(bottom), 1))), axis=1)

# left and right faces (y fixed)
left = np.array(np.meshgrid(
    np.linspace(MIN_X, MAX_X, N_X),
    MIN_Y,
    np.linspace(MIN_Z, MAX_Z, N_Z)
)).T.reshape(-1, 3)
left = np.concatenate((left, np.tile([[0, -1, 0]], (len(left), 1))), axis=1)

right = np.array(np.meshgrid(
    np.linspace(MIN_X, MAX_X, N_X),
    MAX_Y,
    np.linspace(MIN_Z, MAX_Z, N_Z)
)).T.reshape(-1, 3)
right = np.concatenate((right, np.tile([[0, 1, 0]], (len(right), 1))), axis=1)

# NOTE: dtype=object is needed since faces have different number of points
voxel = np.array([front, back, top, bottom, left, right], dtype=object)


# ----------------------------------------------------------------------
# ROTATION AROUND Y (same as your Ry)
# ----------------------------------------------------------------------
def Ry(angle, degrees=True):
    if degrees:
        angle = math.radians(angle)
    cy = math.cos(angle)
    sy = math.sin(angle)
    return np.array(
        [[cy, 0, -sy, 0],
         [0,  1,  0,  0],
         [sy, 0,  cy, 0],
         [0,  0,  0,  1]],
        dtype=np.float32
    )


# ----------------------------------------------------------------------
# 2D IMAGE -> POINT CLOUD (FIXED: safer neighbor checks, no stray f.close())
# ----------------------------------------------------------------------
def img_to_point_cloud(input_image, voxel):
    """
    input_image: H x W (with padding already added outside)
    voxel: [6] object array with faces (front/back/top/bottom/left/right).
    Returns: (N_points, 6) array with [x,y,z,nx,ny,nz]
    """
    non_zero_coord = np.transpose(np.nonzero(input_image))

    if len(non_zero_coord) == 0:
        return np.zeros((0, 6), dtype=np.float32)

    # fast lookup for occupancy
    occupied = set(map(tuple, non_zero_coord))

    cloud_parts = []

    for x, y in non_zero_coord:
        components = [0, 1]  # front + back always

        # top (x-1, y)
        if (x - 1, y) not in occupied:
            components.append(2)

        # bottom (x+1, y)
        if (x + 1, y) not in occupied:
            components.append(3)

        # left (x, y-1)
        if (x, y - 1) not in occupied:
            components.append(4)

        # right (x, y+1)
        if (x, y + 1) not in occupied:
            components.append(5)

        pixel_cloud = np.concatenate(voxel[components], axis=0).copy()

        # move voxel to its pixel position
        pixel_cloud[:, 0] += x
        pixel_cloud[:, 1] += y

        cloud_parts.append(pixel_cloud)

    cloud = np.concatenate(cloud_parts, axis=0)

    # scale to 0-1 along largest dimension
    xyzmin = np.min(cloud[:, :3], axis=0)
    xyzmax = np.max(cloud[:, :3], axis=0)
    diff = xyzmax - xyzmin
    axis = np.argmax(diff)

    cloud[:, :3] = (cloud[:, :3] - xyzmin[axis]) / diff[axis]

    # zero-mean
    cloud[:, :3] -= np.mean(cloud[:, :3], axis=0)

    return cloud.astype(np.float32)


# ----------------------------------------------------------------------
# HDF5 SAVER (unchanged logic, just cleaned)
# ----------------------------------------------------------------------
def save_dataset(X, y, voxel, output, shape=(28, 28)):
    """
    X: (N, H, W) array of images (0–1 or 0–255)
    y: (N,) labels
    """
    img = np.zeros((shape[0] + 2, shape[1] + 2), dtype=np.float32)
    R = Ry(90)  # rotate to vertical

    with h5py.File(output, "w") as hf:
        for i in trange(len(X)):
            # center into padded image
            img[1:-1, 1:-1] = X[i].reshape(shape)

            data = img_to_point_cloud(img, voxel)
            pts = data[:, :3]
            normals = data[:, 3:]

            # apply rotation
            transf = np.concatenate(
                [pts, np.ones((pts.shape[0], 1), dtype=np.float32)], axis=1
            )
            transf = transf @ R  # (N,4) @ (4,4) -> (N,4)
            pts_rot = transf[:, :3]

            grp = hf.create_group(str(i))
            grp.create_dataset("img", data=img, compression="gzip")
            grp.create_dataset("points", data=pts_rot, compression="gzip")
            grp.create_dataset("normals", data=normals, compression="gzip")
            grp.attrs["label"] = int(y[i])


# ----------------------------------------------------------------------
# USE PYTORCH / TORCHVISION MNIST INSTEAD OF mnist.pkl.gz
# ----------------------------------------------------------------------
OUTPUT_TRAIN = "train.h5"
OUTPUT_VALID = "valid.h5"
OUTPUT_TEST  = "test.h5"

# N_TRAIN = 50000
# N_VALID = 10000
# N_TEST  = 10000

N_TRAIN = 5000
N_VALID = 1000
N_TEST  = 1000


def main():
    # 1) load MNIST from torchvision
    train_ds = datasets.MNIST(root="data", train=True, download=True)
    test_ds  = datasets.MNIST(root="data", train=False, download=True)

    # torchvision stores images as uint8 [0..255], shape (N, 28, 28)
    X_train = train_ds.data.numpy().astype(np.float32) / 255.0
    y_train = train_ds.targets.numpy().astype(np.int64)

    X_test = test_ds.data.numpy().astype(np.float32) / 255.0
    y_test = test_ds.targets.numpy().astype(np.int64)

    # here: simple split
    #  - train: first N_TRAIN of training set
    #  - valid: first N_VALID of test set
    #  - test:  next N_TEST of test set
    X_train_split = X_train[:N_TRAIN]
    y_train_split = y_train[:N_TRAIN]

    X_valid_split = X_train[N_TRAIN:N_TRAIN + N_VALID]
    y_valid_split = y_train[N_TRAIN:N_TRAIN + N_VALID]

    X_test_split = X_test[:N_TEST]
    y_test_split = y_test[:N_TEST]

    # 2) save each split as your 3D point-cloud dataset
    if not os.path.exists(OUTPUT_TRAIN):
        print("Saving", OUTPUT_TRAIN)
        save_dataset(X_train_split, y_train_split, voxel, OUTPUT_TRAIN)
    else:
        print(OUTPUT_TRAIN, "already exists")

    if not os.path.exists(OUTPUT_VALID):
        print("Saving", OUTPUT_VALID)
        save_dataset(X_valid_split, y_valid_split, voxel, OUTPUT_VALID)
    else:
        print(OUTPUT_VALID, "already exists")

    if not os.path.exists(OUTPUT_TEST):
        print("Saving", OUTPUT_TEST)
        save_dataset(X_test_split, y_test_split, voxel, OUTPUT_TEST)
    else:
        print(OUTPUT_TEST, "already exists")


if __name__ == "__main__":
    main()
