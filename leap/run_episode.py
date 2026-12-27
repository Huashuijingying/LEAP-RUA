"""One episode: perceive, form beliefs, plan, check in Lean, execute."""

import argparse
import json
import os
import numpy as np
from libero.libero.envs import OffScreenRenderEnv
from perception.mock import MockPerception
from leap.beliefs import estimate
from leap.checker import check
from leap.executor import Runner

BDDL = os.path.join(
    os.environ.get('LIBERO_PRO_ROOT', os.path.join('scratch', 'LIBERO-PRO')),
    'libero', 'libero', 'bddl_files', 'libero_goal',
    'put_the_cream_cheese_in_the_bowl.bddl')


def mask_of_body(env, packet, name, max_px=None):
    if max_px == 'auto':
        max_px = int(0.35 * packet.masks.size)
    labels = getattr(packet, 'labels', {}) or {}
    hits = [i for i, n in labels.items() if n == name]
    if hits:
        import numpy as _np
        from perception.mock import unproject as _unproject
        P = env.sim.data.body_xpos[env.sim.model.body_name2id(name)]
        def _dist(i):
            vv, uu = _np.where(packet.masks == i)
            c = _unproject(packet, _np.stack([uu, vv], axis=1)).mean(axis=0)
            return float(_np.linalg.norm(c - P))
        hits.sort(key=_dist)
        return int(hits[0])
    sim, m = env.sim, env.sim.model
    P = sim.data.body_xpos[m.body_name2id(name)]
    v = packet.T_wc[:3, :3].T @ (P - packet.T_wc[:3, 3])
    u = packet.K[0, 0] * v[0] / (-v[2]) + packet.K[0, 2]
    y = packet.K[1, 2] - packet.K[1, 1] * v[1] / (-v[2])
    ui, yi = int(round(u)), int(round(y))
    if not (0 <= ui < packet.masks.shape[1] and 0 <= yi < packet.masks.shape[0]):
        return 0
    if max_px is not None:
        # a hollow container: its centre pixel is the floor inside the opening,
        # so pick the mask whose bounding box encloses the projected centre
        import numpy as _np
        from perception.mock import unproject as _unproject
        cands = []
        for pid in [i for i in _np.unique(packet.masks) if i != 0]:
            vv, uu = _np.where(packet.masks == pid)
            if len(uu) < 30 or len(uu) > max_px:
                continue
            if uu.min() <= ui <= uu.max() and vv.min() <= yi <= vv.max():
                c = _unproject(packet, _np.stack([uu, vv], axis=1)).mean(axis=0)
                cands.append((float(_np.linalg.norm(c - P)), int(pid)))
        if cands:
            return min(cands)[1]
    fallback = int(packet.masks[yi, ui])
    if fallback != 0 and (max_px is None or int((packet.masks == fallback).sum()) <= max_px):
        return fallback
    # robust: among nearby mask ids pick the one whose 3D centroid is closest
    best, best_id = 1e9, fallback
    import numpy as _np
    from perception.mock import unproject as _unproject
    for pid in [i for i in _np.unique(packet.masks) if i != 0]:
        vv, uu = _np.where(packet.masks == pid)
        if len(uu) < 12 or (max_px is not None and len(uu) > max_px):
            continue
        c = _unproject(packet, _np.stack([uu, vv], axis=1)).mean(axis=0)
        d = float(_np.linalg.norm(c - P))
        if d < best:
            best, best_id = d, int(pid)
    radius = 0.35 if max_px is not None else 0.2
    if best < radius:
        return best_id
    if max_px is not None and fallback != 0 and int((packet.masks == fallback).sum()) > max_px:
        return 0
    return fallback


def build_plan(beliefs, dz, dx=0.0, dy=0.0, drop=0.06, pdx=0.0, pdy=0.0, lift_extra=0.0,
               yaw=0, pitch=0, approach_az=0):
    mid = lambda t: (t[0] + t[1]) / 2.0
    bx, by = mid(beliefs.bowl_x), mid(beliefs.bowl_y)
    px, py = mid(beliefs.plate_x), mid(beliefs.plate_y)
    top = mid(beliefs.bowl_z)
    plate_top = mid(beliefs.plate_z)
    table = mid(beliefs.table_z)
    grasp = max(top + dz, beliefs.table_z[1] + 0.006)
    obj_bottom = mid(beliefs.obj_bottom)
    below = max(0.0, grasp - obj_bottom)
    lift = max(table + 0.15, top + 0.10, plate_top + 0.03 + lift_extra,
               plate_top + below + 0.04)
    lift = min(lift, table + 0.75)   # stay inside the workspace ceiling
    return {
        'graspX': round(1000 * (bx + dx)), 'graspY': round(1000 * (by + dy)),
        'graspZ': round(1000 * grasp), 'liftZ': round(1000 * lift),
        'placeX': round(1000 * (px + pdx)), 'placeY': round(1000 * (py + pdy)),
        'placeZ': round(1000 * (plate_top + drop)),
        'offX': 0, 'offY': 0, 'offZ': 0,
        'graspYaw': int(round(yaw)), 'graspPitch': int(round(pitch)),
        'approachAz': int(round(approach_az)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--perception', choices=['oracle', 'noisy'], default='oracle')
    ap.add_argument('--belief', choices=['point', 'interval'], default='interval')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    env = OffScreenRenderEnv(bddl_file_name=BDDL, camera_heights=256, camera_widths=256,
                             camera_depths=True, camera_segmentations='instance')
    obs = env.reset()
    for _ in range(5):
        obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, -1.0]))
    perc = MockPerception(env, cameras=['agentview'], mode=args.perception, seed=args.seed)
    packet = perc.capture(obs)['agentview']
    oid = mask_of_body(env, packet, 'cream_cheese_1_main')
    tid = mask_of_body(env, packet, 'akita_black_bowl_1_main')
    beliefs = estimate(packet, oid, tid)
    if beliefs is None:
        print(json.dumps({'ok': False, 'reason': 'perception'}))
        return
    used = beliefs if args.belief == 'interval' else beliefs.collapse()
    scene = used.as_mm()

    runner = Runner(env)
    runner.obs = obs
    attempts = []
    success = False
    chosen = None
    for dz in (-0.02, -0.04, 0.0):
        for dx, dy in ((0.0, 0.0),):
            plan = build_plan(used, dz, dx, dy)
            admitted, rows = check(scene, plan)
            if not admitted:
                continue
            ok, q = runner.try_grasp(plan)
            attempts.append({'dz': dz, 'dx': dx, 'dy': dy, 'graspZ': plan['graspZ'],
                             'fingers': [round(float(x), 4) for x in q], 'grasped': ok})
            if ok:
                runner.deliver(plan)
                success = bool(env.check_success())
                chosen = plan
                break
            g = np.array([plan['graspX'], plan['graspY'], plan['graspZ']]) / 1000.0
            runner.grip(-1.0, n=10)
            runner.move_to([g[0], g[1], plan['liftZ'] / 1000.0], gripper=-1.0)
        if success:
            break

    result = {'perception': args.perception, 'belief': args.belief, 'seed': args.seed,
              'beliefs_mm': scene, 'attempts': attempts, 'success': success,
              'steps': runner.steps, 'plan': chosen,
              'gt': {'bowl': [round(float(x), 3) for x in
                              env.sim.data.body_xpos[env.sim.model.body_name2id('akita_black_bowl_1_main')]],
                     'obj_final': [round(float(x), 3) for x in
                              env.sim.data.body_xpos[env.sim.model.body_name2id('cream_cheese_1_main')]]}}
    print(json.dumps(result, indent=1))
    if args.out:
        with open(args.out, 'w') as f:
            json.dump(result, f, indent=1)
    env.close()


if __name__ == '__main__':
    main()
