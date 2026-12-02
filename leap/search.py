"""Model-free search over plan parameters, scored by the Lean checker."""
import itertools
import time
from .checker import check
from .run_episode import build_plan


def _score(scene, plan, params):
    ok, rows = check(scene, plan, params)
    margin = min(rows.values()) if rows else -10**9
    return margin, rows, ok


def search(beliefs, params=None, budget=1000, coarse_only=False, poses=None):
    """Grid over grasp offset / drop / lift / place offset, then refine."""
    scene = beliefs.as_mm()
    t0 = time.time()
    evals = 0
    best = None

    def consider(gx, gy, gz, drop, lift_extra, px, py, yaw=0, mode=0):
        nonlocal evals, best
        plan = build_plan(beliefs, dz=gz, dx=gx, dy=gy, drop=drop, pdx=px, pdy=py,
                          lift_extra=lift_extra, yaw=yaw, mode=mode)
        margin, rows, ok = _score(scene, plan, params)
        evals += 1
        if best is None or margin > best['margin']:
            best = {'margin': margin, 'plan': plan, 'rows': rows, 'ok': ok,
                    'params': (gx, gy, gz, drop, lift_extra, px, py, yaw, mode)}
        return best

    poses = poses or ((0, 0), (90, 0), (0, 1))
    for yaw, mode in poses:
      for lift_extra in (0.0, 0.04, 0.08):
        for gz in (-0.02, -0.05, -0.08):
            for drop in (0.015, 0.04, 0.07, 0.10):
                for gx, gy in itertools.product((-0.008, 0.0, 0.008), repeat=2):
                    consider(gx, gy, gz, drop, lift_extra, 0.0, 0.0, yaw, mode)
                    if evals >= budget:
                        break
                if evals >= budget:
                    break
            if evals >= budget:
                break
        if evals >= budget:
            break
    if not coarse_only and evals < budget:
        gx, gy, gz, drop, lift_extra, px, py, yaw, mode = best['params']
        for dgx, dgy in itertools.product((-0.004, 0.0, 0.004), repeat=2):
            for dlift in (-0.02, 0.0, 0.02):
                consider(gx + dgx, gy + dgy, gz, drop, lift_extra + dlift, px, py, yaw, mode)
                if evals >= budget:
                    break
            if evals >= budget:
                break
    best['evals'] = evals
    best['seconds'] = round(time.time() - t0, 2)
    return best
