"""Loader for FreiHAND (right hands, 224x224 RGB, 21 3D keypoints per image).

Expected layout after downloading and unzipping FreiHAND into `root`:
    root/training/rgb/00000000.jpg ...
    root/training_xyz.json   # list of 21x3 arrays (metres, camera frame)
    root/training_K.json     # list of 3x3 camera intrinsics

Check the dataset's licence before use or redistribution. Do not commit data
to the repository.
"""
import json
import os

import cv2
import numpy as np


def project(xyz, K):
    """Project (21, 3) camera-frame points to (21, 2) pixel coordinates."""
    xyz = np.asarray(xyz, dtype=float)
    K = np.asarray(K, dtype=float)
    uvw = (K @ xyz.T).T
    return uvw[:, :2] / uvw[:, 2:3]


class FreiHAND:
    def __init__(self, root, n=None):
        self.root = root
        with open(os.path.join(root, "training_xyz.json")) as f:
            self.xyz = json.load(f)
        with open(os.path.join(root, "training_K.json")) as f:
            self.K = json.load(f)
        self.n = len(self.xyz) if n is None else min(n, len(self.xyz))

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        path = os.path.join(self.root, "training", "rgb", f"{i:08d}.jpg")
        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(path)
        return img, project(self.xyz[i], self.K[i])
