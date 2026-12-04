"""Turn mock-perception packets into interval beliefs (metres)."""
from dataclasses import dataclass
import numpy as np
from perception.mock import unproject
from perception.calib import calibrate


@dataclass
class Beliefs:
    bowl_x: tuple
    bowl_y: tuple
    bowl_z: tuple
    bowl_w: tuple
    bowl_m: tuple
    mu: tuple
    plate_x: tuple
    plate_y: tuple
    plate_z: tuple
    table_z: tuple
    rim_r: tuple = (0.0, 0.0)
    rim_d: tuple = (0.0, 0.0)
    floor_z: tuple = (0.0, 0.0)
    obj_wx: tuple = (0.0, 0.0)
    obj_wy: tuple = (0.0, 0.0)
    obj_yaw: tuple = (0.0, 0.0)
    obj_bottom: tuple = (0.0, 0.0)

    def as_mm(self):
        """Checker units: lengths mm, mass g, friction milli."""
        f = lambda t: [int(round(1000 * t[0])), int(round(1000 * t[1]))]
        return {
            'bowlX': f(self.bowl_x), 'bowlY': f(self.bowl_y), 'bowlZ': f(self.bowl_z),
            'bowlW': [int(round(1000 * self.bowl_w[0])), int(round(1000 * self.bowl_w[1]))],
            'bowlM': [int(round(1000 * self.bowl_m[0])), int(round(1000 * self.bowl_m[1]))],
            'mu': [int(round(1000 * self.mu[0])), int(round(1000 * self.mu[1]))],
            'plateX': f(self.plate_x), 'plateY': f(self.plate_y),
            'plateZ': f(self.plate_z), 'tableZ': f(self.table_z),
            'rimR': f(self.rim_r), 'rimD': f(self.rim_d), 'floorZ': f(self.floor_z),
            'objWx': f(self.obj_wx), 'objWy': f(self.obj_wy), 'objYaw': [int(round(self.obj_yaw[0])), int(round(self.obj_yaw[1]))],
            'objBottom': f(self.obj_bottom),
        }

    def collapse(self):
        """Point-belief baseline: every interval becomes its midpoint."""
        mid = lambda t: ((t[0] + t[1]) / 2.0, (t[0] + t[1]) / 2.0)
        return Beliefs(*[mid(getattr(self, f)) for f in (
            'bowl_x', 'bowl_y', 'bowl_z', 'bowl_w', 'bowl_m', 'mu',
            'plate_x', 'plate_y', 'plate_z', 'table_z', 'rim_r', 'rim_d', 'floor_z', 'obj_wx', 'obj_wy', 'obj_yaw')])


def _mask_points(packet, pid, zmin=0.85, zmax=1.35, pct=(5, 95), erode=0):
    mask = (packet.masks == pid).astype(np.uint8)
    if erode:
        import cv2
        eroded = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=int(erode))
        if int(eroded.sum()) >= 10:
            mask = eroded
    vv, uu = np.where(mask > 0)
    if len(uu) < 10:
        return None
    pts = unproject(packet, np.stack([uu, vv], axis=1))
    pts = pts[(pts[:, 2] > zmin) & (pts[:, 2] < zmax)]
    if len(pts) < 10:
        return None
    lo = np.percentile(pts, pct[0], axis=0)
    hi = np.percentile(pts, pct[1], axis=0)
    return pts, lo, hi



def footprint_extents(pts):
    """Object extent along its own axes, robust to a few stray points."""
    xy = pts[:, :2] - pts[:, :2].mean(axis=0)
    w, v = np.linalg.eigh(xy.T @ xy)
    major = v[:, int(np.argmax(w))]
    proj = xy @ major
    perp = xy @ np.array([-major[1], major[0]])
    obj_wx = float(np.percentile(proj, 98) - np.percentile(proj, 2))
    obj_wy = float(np.percentile(perp, 98) - np.percentile(perp, 2))
    obj_yaw = float(np.degrees(np.arctan2(major[1], major[0])) % 180.0)
    return obj_wx, obj_wy, obj_yaw

def estimate(packet, bowl_id, plate_id, table_z=0.9, width_slack=0.006,
             z_slack=0.008, pos_slack=0.006, mass=(0.09, 0.11), mu=(0.45, 0.55)):
    """Build beliefs from one agentview packet and two mask ids."""
    if bowl_id == 0 or plate_id == 0:
        return None
    calibrate(packet, table_z)
    zmin, zmax = table_z - 0.05, table_z + 0.50
    bp = _mask_points(packet, bowl_id, zmin=zmin, zmax=zmax, erode=2)
    pp = _mask_points(packet, plate_id, zmin=zmin, zmax=zmax)
    if bp is None or pp is None:
        return None
    pts, blo, bhi = bp
    # the object mask can leak onto the floor: keep the cluster around the median
    med = np.median(pts[:, :2], axis=0)
    d = np.linalg.norm(pts[:, :2] - med, axis=1)
    keep = d <= np.percentile(d, 90)
    pts = pts[keep]
    blo = (float(np.min(pts[:, 0])), float(np.min(pts[:, 1]))) if False else blo
    bhi = bhi
    zcut = np.percentile(pts[:, 2], 80)
    top_pts = pts[pts[:, 2] >= zcut]
    cx, cy = float(top_pts[:, 0].mean()), float(top_pts[:, 1].mean())
    width = float(bhi[1] - blo[1])   # closing axis of a top-down grasp
    top = float(np.percentile(pts[:, 2], 90))
    obj_wx, obj_wy, obj_yaw = footprint_extents(pts)
    obj_bottom = float(np.percentile(pts[:, 2], 5))
    zmax_t = float(pp[0][:, 2].max())
    rim = pp[0][pp[0][:, 2] > zmax_t - 0.01]
    tcx, tcy = float(rim[:, 0].mean()), float(rim[:, 1].mean())
    radius = float(np.max(np.linalg.norm(rim[:, :2] - np.array([tcx, tcy]), axis=1)))
    rim_z = zmax_t
    if radius < 0.02 or radius > 0.40:
        return None
    if abs(rim_z - table_z) > 1.0:
        return None
    return Beliefs(
        bowl_x=(cx - pos_slack, cx + pos_slack),
        bowl_y=(cy - pos_slack, cy + pos_slack),
        bowl_z=(top - z_slack, top + z_slack),
        bowl_w=(width - width_slack, width + width_slack),
        bowl_m=mass,
        mu=mu,
        plate_x=(tcx - pos_slack, tcx + pos_slack),
        plate_y=(tcy - pos_slack, tcy + pos_slack),
        plate_z=(rim_z - z_slack, rim_z + z_slack),
        table_z=(table_z - 0.004, table_z + 0.004),
        rim_r=(radius - 0.008, radius + 0.008),
        rim_d=(rim_z - table_z - 0.01, rim_z - table_z + 0.01),
        floor_z=(table_z - 0.004, table_z + 0.004),
        obj_wx=(obj_wx - 0.006, obj_wx + 0.006),
        obj_wy=(obj_wy - 0.006, obj_wy + 0.006),
        obj_yaw=(obj_yaw - 6.0, obj_yaw + 6.0),
        obj_bottom=(obj_bottom - z_slack, obj_bottom + z_slack),
    )


def combine_beliefs(bs, pos_margin=0.004, size_margin=0.002):
    """Median over observations, half-width from the observed spread (2.5*MAD)."""
    def agg(vals, margin):
        c = float(np.median(vals))
        mad = float(np.median(np.abs(np.asarray(vals) - c)))
        half = max(2.5 * mad, margin)
        return (c - half, c + half)
    fields = ['bowl_x', 'bowl_y', 'bowl_z', 'bowl_w', 'plate_x', 'plate_y', 'plate_z',
              'rim_r', 'rim_d', 'floor_z', 'table_z', 'obj_wx', 'obj_wy', 'obj_yaw',
              'obj_bottom']
    out = {}
    for f in fields:
        mids = [0.5 * (getattr(b, f)[0] + getattr(b, f)[1]) for b in bs]
        if f == 'obj_yaw':
            out[f] = agg(mids, 5.0)
        elif f in ('bowl_w', 'rim_r', 'rim_d', 'obj_wx', 'obj_wy'):
            out[f] = agg(mids, size_margin)
        else:
            out[f] = agg(mids, pos_margin)
    out['bowl_m'] = bs[-1].bowl_m
    out['mu'] = bs[-1].mu
    return Beliefs(**out)
