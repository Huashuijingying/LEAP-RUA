"""Model-free search over continuous grasp poses, scored by the Lean checker."""
import itertools
import time
import numpy as np
from .checker import check
from .run_episode import build_plan

LAMBDA_PATH = 0.002   # score penalty per mm of EEF travel


def _score(scene, plan, params):
    ok, rows = check(scene, plan, params)
    margin = min(rows.values()) if rows else -10**9
    return margin, rows, ok


def _path_mm(plan):
    g = np.array([plan['graspX'], plan['graspY'], plan['graspZ']], dtype=float)
    l = np.array([plan['graspX'], plan['graspY'], plan['liftZ']], dtype=float)
    p = np.array([plan['placeX'], plan['placeY'], plan['placeZ']], dtype=float)
    return float(np.linalg.norm(g) + np.linalg.norm(l - g) + np.linalg.norm(p - l))


def search(beliefs, params=None, budget=700, seed=0, filter_fn=None):
    """Random sampling over the continuous pose, then coordinate refinement."""
    scene = beliefs.as_mm()
    rng = np.random.default_rng(seed)
    t0 = time.time()
    evals = 0
    best = None

    def consider(yaw, pitch, az, gx, gy, dz, drop, lift_extra):
        nonlocal evals, best
        plan = build_plan(beliefs, dz=dz, dx=gx, dy=gy, drop=drop, lift_extra=lift_extra,
                          yaw=yaw, pitch=pitch, approach_az=az)
        if filter_fn is not None and not filter_fn(plan):
            return
        margin, rows, ok = _score(scene, plan, params)
        evals += 1
        score = margin - LAMBDA_PATH * _path_mm(plan)
        if best is None or score > best['score']:
            best = {'score': score, 'margin': margin, 'plan': plan, 'rows': rows,
                    'ok': ok, 'params': (yaw, pitch, az, gx, gy, dz, drop, lift_extra)}

    n_random = int(budget * 0.55)
    for _ in range(n_random):
        consider(int(rng.integers(0, 180) // 15 * 15),
                 int(rng.choice([0, 15, 30, 45, 60, 75, 90])),
                 int(rng.integers(0, 8) * 45),
                 float(rng.uniform(-0.01, 0.01)), float(rng.uniform(-0.01, 0.01)),
                 float(rng.choice([-0.02, -0.05, -0.08])),
                 float(rng.uniform(0.015, 0.12)),
                 float(rng.choice([0.0, 0.04, 0.08])))
    if best is not None:
        yaw, pitch, az, gx, gy, dz, drop, lift_extra = best['params']
        steps = [(8, 15, 0.02, 0.008), (4, 10, 0.01, 0.004), (2, 5, 0.005, 0.002)]
        for yaw_step, pitch_step, drop_step, xy_step in steps:
            for dyaw in (-yaw_step, 0, yaw_step):
                for dpitch in (-pitch_step, 0, pitch_step):
                    for ddrop in (-drop_step, 0, drop_step):
                        for dxy in ((-xy_step, 0.0), (0.0, -xy_step), (0.0, xy_step), (xy_step, 0.0), (0.0, 0.0)):
                            if evals >= budget:
                                break
                            consider(int(yaw + dyaw), int(np.clip(pitch + dpitch, 0, 90)), az,
                                     gx + dxy[0], gy + dxy[1], dz, drop + ddrop, lift_extra)
                        if evals >= budget:
                            break
                    if evals >= budget:
                        break
                if evals >= budget:
                    break
            if evals >= budget or best is None:
                break
            yaw, pitch, az, gx, gy, dz, drop, lift_extra = best['params']
    best['evals'] = evals
    best['seconds'] = round(time.time() - t0, 2)
    return best
