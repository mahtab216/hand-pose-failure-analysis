import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from handpose import degradations as dg                 # noqa: E402
from handpose.dataset import project                     # noqa: E402
from handpose.metrics import is_failure, pck             # noqa: E402


def _gt():
    return np.array([[10, 10], [50, 10], [10, 60], [50, 60], [30, 35]], float)


def test_pck_perfect_and_nan():
    gt = _gt()
    assert pck(gt, gt) == 1.0
    assert pck(np.full_like(gt, np.nan), gt) == 0.0


def test_failure_when_not_detected():
    gt = _gt()
    assert is_failure(np.full_like(gt, np.nan), gt)
    assert not is_failure(gt, gt)


def test_motion_blur_preserves_shape_and_blurs():
    img = np.zeros((64, 64, 3), np.uint8)
    img[:, 32] = 255
    out = dg.motion_blur(img, length=9, angle=0)
    assert out.shape == img.shape
    assert out.max() < 255 and out.sum() > 0


def test_occlusion_mask_matches_keypoints():
    img = np.full((100, 100, 3), 200, np.uint8)
    kp = np.array([[20, 20], [80, 80]], float)
    rng = np.random.default_rng(0)
    out, mask = dg.occlude(img, kp, size_frac=0.3, rng=rng)
    assert mask.any()
    for (x, y), m in zip(kp, mask):
        if m:
            assert out[int(y), int(x)].tolist() == [127, 127, 127]


def test_degradations_are_seeded():
    img = np.full((32, 32, 3), 100, np.uint8)
    a = dg.gaussian_noise(img, 10, rng=np.random.default_rng(1))
    b = dg.gaussian_noise(img, 10, rng=np.random.default_rng(1))
    assert (a == b).all()


def test_projection_pinhole():
    K = np.array([[500, 0, 112], [0, 500, 112], [0, 0, 1]], float)
    xyz = np.array([[0, 0, 1.0], [0.1, 0, 1.0]])
    uv = project(xyz, K)
    assert np.allclose(uv[0], [112, 112]) and np.allclose(uv[1], [162, 112])
