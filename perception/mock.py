"""Mock perception for the simulator: depth + instance masks in the packet
shape the real DA3/SAM3 front end would produce.

Two modes:
  oracle - simulator truth, no noise (pipeline bring-up)
  noisy  - bounded perturbations so interval beliefs can be tested (calibration)
"""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class SensorPacket:
    """One camera view, already upright and metric."""
    camera: str
    rgb: np.ndarray          # (H, W, 3) uint8
    depth: np.ndarray        # (H, W) float32, metres along the optical axis
    masks: np.ndarray        # (H, W) int32, instance ids, 0 = background
    K: np.ndarray            # (3, 3) intrinsics
    T_wc: np.ndarray         # (4, 4) camera-to-world
    depth_status: str = 'aligned'   # aligned | metric_model | relative
    scale: float = 1.0               # depth-scale correction from plane calibration
    scale_calibrated: bool = False
    frame: int = 0
    meta: dict = field(default_factory=dict)
    labels: dict = field(default_factory=dict)   # instance id -> body name (mock semantics)


def _intrinsics(fovy_deg, height):
    f = 0.5 * height / np.tan(np.radians(fovy_deg) / 2.0)
    return np.array([[f, 0.0, 0.0], [0.0, f, 0.0], [0.0, 0.0, 1.0]])


def depth_to_metres(raw, znear, zfar, extent):
    """MuJoCo stores a normalised depth buffer; this is the dm_control inverse."""
    near = znear * extent
    far = zfar * extent
    return (near / (1.0 - raw * (1.0 - near / far))).astype(np.float32)


class MockPerception:
    def __init__(self, env, cameras=("agentview",), mode="oracle", seed=0,
                 depth_scale=0.02, depth_px_sigma=0.01, ext_rot_deg=0.3,
                 ext_trans_m=0.003, mask_px=1, drop_small=0.05, drop_view=0.1):
        self.env = env
        self.sim = env.sim
        self.cameras = tuple(cameras)
        self.mode = mode
        self.rng = np.random.default_rng(seed)
        self.depth_scale = depth_scale
        self.depth_px_sigma = depth_px_sigma
        self.ext_rot_deg = ext_rot_deg
        self.ext_trans_m = ext_trans_m
        self.mask_px = mask_px
        self.drop_small = drop_small
        self.drop_view = drop_view
        self.frame = 0

    def _camera_pose(self, cam):
        sim, m = self.sim, self.sim.model
        cid = m.camera_name2id(cam)
        R = sim.data.cam_xmat[cid].reshape(3, 3).copy()
        t = sim.data.cam_xpos[cid].copy()
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = t
        return T, float(m.cam_fovy[cid])

    def _perturb_pose(self, T):
        if self.mode == 'oracle':
            return T
        ang = np.radians(self.rng.uniform(-self.ext_rot_deg, self.ext_rot_deg))
        axis = self.rng.normal(size=3); axis /= np.linalg.norm(axis)
        Kx = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        dR = np.eye(3) + np.sin(ang) * Kx + (1 - np.cos(ang)) * (Kx @ Kx)
        T2 = T.copy()
        T2[:3, :3] = dR @ T[:3, :3]
        T2[:3, 3] = T[:3, 3] + self.rng.normal(0, self.ext_trans_m / 3, size=3)
        return T2

    def _perturb_depth(self, z):
        if self.mode == 'oracle':
            return z
        s = self.rng.uniform(-self.depth_scale, self.depth_scale)
        noise = self.rng.normal(0, self.depth_px_sigma, size=z.shape)
        return (z * (1.0 + s) * (1.0 + noise)).astype(np.float32)

    def _perturb_masks(self, seg):
        if self.mode == 'oracle':
            return seg
        out = seg.copy()
        ids = [i for i in np.unique(out) if i != 0]
        for i in ids:
            m = out == i
            if m.sum() < 200 and self.rng.random() < self.drop_small:
                out[m] = 0
                continue
            r = self.rng.random()
            if r < 0.25:
                out[self._erode(m)] = i
            elif r < 0.5:
                out[self._dilate(m)] = i
        return out

    @staticmethod
    def _neighbours(m):
        h, w = m.shape
        p = np.pad(m, 1, constant_values=False)
        return [p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
                for dy in (-1, 0, 1) for dx in (-1, 0, 1)]

    @classmethod
    def _erode(cls, m):
        return np.logical_and.reduce(cls._neighbours(m))

    @classmethod
    def _dilate(cls, m):
        return np.logical_or.reduce(cls._neighbours(m))


    def _labels(self, packet, radius=0.15):
        """Emulate a promptable segmenter: name each instance by the body whose
        projected centre falls inside it, else by the nearest body centroid."""
        m = self.sim.model
        H, W = packet.masks.shape
        proj = []
        for bid in range(m.nbody):
            P = self.sim.data.body_xpos[bid]
            v = packet.T_wc[:3, :3].T @ (P - packet.T_wc[:3, 3])
            if -v[2] <= 1e-6:
                continue
            u = packet.K[0, 0] * v[0] / (-v[2]) + packet.K[0, 2]
            y = packet.K[1, 2] - packet.K[1, 1] * v[1] / (-v[2])
            ui, yi = int(round(u)), int(round(y))
            if 0 <= ui < W and 0 <= yi < H:
                proj.append((bid, ui, yi))
        labels = {}
        for pid in [int(i) for i in np.unique(packet.masks) if i != 0]:
            vv, uu = np.where(packet.masks == pid)
            if len(uu) < 8 or len(uu) > 0.35 * packet.masks.size:
                continue
            inside = [bid for bid, ui, yi in proj if packet.masks[yi, ui] == pid]
            pts = unproject(packet, np.stack([uu[::3], vv[::3]], axis=1))
            c = pts.mean(axis=0)
            if inside:
                bid = min(inside, key=lambda b: float(np.linalg.norm(self.sim.data.body_xpos[b] - c)))
                labels[pid] = m.body_id2name(bid)
                continue
            best, best_id = 1e9, -1
            for bid in range(m.nbody):
                d = float(np.linalg.norm(self.sim.data.body_xpos[bid] - c))
                if d < best:
                    best, best_id = d, bid
            if best_id >= 0 and best < radius:
                labels[pid] = m.body_id2name(best_id)
        return labels

    def capture(self, obs):
        m = self.sim.model
        znear, zfar = float(m.vis.map.znear), float(m.vis.map.zfar)
        extent = float(m.stat.extent)
        packets = {}
        H = W = None
        for cam in self.cameras:
            if self.mode == 'noisy' and self.rng.random() < self.drop_view:
                continue
            rgb = np.asarray(obs[f'{cam}_image'])[::-1]
            raw = np.asarray(obs[f'{cam}_depth']).astype(np.float64).squeeze(-1)[::-1]
            seg = np.asarray(obs[f'{cam}_segmentation_instance']).astype(np.int32).squeeze()[::-1]
            z = depth_to_metres(raw, znear, zfar, extent)
            z = self._perturb_depth(z)
            seg = self._perturb_masks(seg)
            H, W = z.shape
            T, fovy = self._camera_pose(cam)
            T = self._perturb_pose(T)
            K = _intrinsics(fovy, H)
            K[0, 2] = W / 2.0
            K[1, 2] = H / 2.0
            pk = SensorPacket(
                camera=cam, rgb=rgb, depth=z, masks=seg, K=K, T_wc=T,
                depth_status='aligned', frame=self.frame,
                meta={'mode': self.mode, 'noise': {'depth_scale': self.depth_scale,
                                                   'ext_rot_deg': self.ext_rot_deg} if self.mode == 'noisy' else {}})
            pk.labels = self._labels(pk)
            packets[cam] = pk
        self.frame += 1
        return packets


def unproject(packet, pixels):
    """pixels: (N,2) as (u,v) -> world points using the packet depth."""
    u = pixels[:, 0].astype(int); v = pixels[:, 1].astype(int)
    z = packet.depth[v, u].astype(np.float64)
    fx, fy = packet.K[0, 0], packet.K[1, 1]
    cx, cy = packet.K[0, 2], packet.K[1, 2]
    x = (u - cx) / fx * z
    y = (cy - v) / fy * z
    # MuJoCo cameras look down -Z, so a point in front has z_cam = -depth
    pts_cam = np.stack([x, y, -z], axis=1)
    R, t = packet.T_wc[:3, :3], packet.T_wc[:3, 3]
    return (pts_cam @ R.T) * float(getattr(packet, 'scale', 1.0)) + t
