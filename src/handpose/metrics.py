"""Evaluation metrics for 2D hand keypoints.

Errors are normalised by hand size (diagonal of the ground-truth keypoint
bounding box), so scores are comparable across images and datasets.
A missing prediction (NaN) counts as a failure, not as zero error.
"""
import numpy as np


def hand_scale(gt):
    """Diagonal of the ground-truth keypoint bounding box. gt: (K, 2)."""
    gt = np.asarray(gt, dtype=float)
    return float(np.linalg.norm(gt.max(axis=0) - gt.min(axis=0)))


def normalized_errors(pred, gt):
    """Per-keypoint error divided by hand scale. Returns (K,) with NaN if no prediction."""
    pred = np.asarray(pred, dtype=float)
    gt = np.asarray(gt, dtype=float)
    return np.linalg.norm(pred - gt, axis=1) / hand_scale(gt)


def pck(pred, gt, thr=0.1):
    """Fraction of keypoints within `thr` x hand scale. NaN predictions count as misses."""
    err = normalized_errors(pred, gt)
    return float(np.mean(np.nan_to_num(err, nan=np.inf) <= thr))


def is_detected(pred):
    return not np.isnan(np.asarray(pred, dtype=float)).any()


def is_failure(pred, gt, thr=0.1, min_pck=0.5):
    """A sample fails if nothing was detected or fewer than `min_pck` of joints are accurate."""
    if not is_detected(pred):
        return True
    return pck(pred, gt, thr) < min_pck
