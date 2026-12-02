"""Depth-scale calibration from the dominant support plane."""
import numpy as np
from perception.mock import unproject


def estimate_scale(packet, table_z, step=6, thresh=0.006, iters=240, seed=0):
    H, W = packet.depth.shape
    uu, vv = np.meshgrid(np.arange(0, W, step), np.arange(0, H, step))
    pts = unproject(packet, np.stack([uu.ravel(), vv.ravel()], axis=1))
    rng = np.random.default_rng(seed)
    best = (0, None)
    for _ in range(iters):
        idx = rng.choice(len(pts), 3, replace=False)
        p0, p1, p2 = pts[idx]
        n = np.cross(p1 - p0, p2 - p0)
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n = n / nn
        count = int((np.abs((pts - p0) @ n) < thresh).sum())
        if count > best[0]:
            best = (count, np.abs((pts - p0) @ n) < thresh)
    if best[1] is None:
        return 1.0, 0
    inliers = pts[best[1]]
    cz = float(packet.T_wc[2, 3])
    mz = float(inliers[:, 2].mean())
    if abs(mz - cz) < 0.2:
        return 1.0, len(inliers)
    s = (table_z - cz) / (mz - cz)
    return float(np.clip(s, 0.8, 1.2)), len(inliers)


def calibrate(packet, table_z):
    if getattr(packet, 'scale_calibrated', False):
        return packet.scale
    s, n_in = estimate_scale(packet, table_z)
    packet.scale = s
    packet.scale_calibrated = True
    packet.meta['depth_scale_est'] = round(s, 4)
    packet.meta['plane_inliers'] = n_in
    return s
