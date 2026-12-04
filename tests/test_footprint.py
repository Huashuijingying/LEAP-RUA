"""Unit tests for the robust footprint estimator."""
import numpy as np
from leap.beliefs import footprint_extents


def _cloud(n=400, w=0.040, d=0.020, outliers=4, seed=0):
    rng = np.random.default_rng(seed)
    xy = np.stack([rng.uniform(-w/2, w/2, n), rng.uniform(-d/2, d/2, n)], axis=1)
    z = rng.uniform(0.0, 0.03, (n, 1))
    pts = np.concatenate([xy, z], axis=1)
    far = np.stack([rng.uniform(0.25, 0.35, outliers), rng.uniform(-0.01, 0.01, outliers)], axis=1)
    far = np.concatenate([far, np.zeros((outliers, 1))], axis=1)
    return np.concatenate([pts, far], axis=0)


def test_extents_are_robust_to_outliers():
    wx, wy, _ = footprint_extents(_cloud())
    assert abs(wx - 0.040) < 0.008, wx
    assert abs(wy - 0.020) < 0.008, wy


def test_extents_follow_a_rotated_box():
    rng = np.random.default_rng(1)
    xy = np.stack([rng.uniform(-0.03, 0.03, 500), rng.uniform(-0.01, 0.01, 500)], axis=1)
    th = np.radians(30.0)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    xy = xy @ R.T
    pts = np.concatenate([xy, np.zeros((len(xy), 1))], axis=1)
    wx, wy, yaw = footprint_extents(pts)
    assert abs(wx - 0.060) < 0.006, wx
    assert abs(wy - 0.020) < 0.006, wy
