"""Minimal LEAP-Harness: observe -> think -> compose -> solve -> verify -> execute."""
import json
import cv2
import os
import time
import numpy as np
from perception.mock import MockPerception
from leap.beliefs import estimate, combine_beliefs
from leap.checker import PARAMS
from leap.search import search as solve_search
from leap.run_episode import mask_of_body
from harness.render import Video
from harness.formalizer import write_family
from harness import calib
from leap.ik import solve_ik

SAFETY_ROWS = ('approach_clearance', 'closing_width', 'finger_clearance', 'grasp_centred',
               'grasp_friction', 'grasp_width_closed', 'grasp_width_open', 'lift_height',
               'place_distance', 'release_window', 'transport_body_clearance',
               'transport_clearance', 'workspace')
from harness.decide import decide




def _qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz])


def _qconj(q):
    return np.array([-q[0], -q[1], -q[2], q[3]])


def _qaxis(q):
    if q[3] < 0:
        q = -q
    ang = 2.0 * np.arccos(np.clip(q[3], -1.0, 1.0))
    s = np.sqrt(max(1e-12, 1.0 - q[3] * q[3]))
    if ang < 1e-4:
        return np.array([0.0, 0.0, 1.0]), 0.0
    return q[:3] / s, ang


def _qrot(axis, ang):
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    s = np.sin(ang / 2.0)
    return np.array([axis[0] * s, axis[1] * s, axis[2] * s, np.cos(ang / 2.0)])


def _quat_matrix(q):
    x, y, z, w = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]])

class Harness:
    def __init__(self, env, video, task=None, perception='noisy', seed=0,
                 cameras=('agentview', 'robot0_eye_in_hand'), n_obs=5, max_attempts=10,
                 time_budget=0, out_dir='harness/out/llm_run', control='osc'):
        self.env, self.video, self.cfg = env, video, task
        self.task = task['name']
        self.perception, self.seed = perception, seed
        self.cameras = cameras
        self.n_obs = n_obs
        self.max_attempts = max_attempts
        self.attempt = 0
        self.time_budget = time_budget
        self.deadline = time.time() + time_budget if time_budget else 1e18
        self.out_dir = out_dir
        self.table = task['table']
        self.t0 = time.time()
        self.step = 0
        self.obs = None
        self.packets = []
        self.beliefs = None
        self.plan = None
        self.rows = None
        self.obj_before = None
        self.calib = calib.load()
        self.control = control
        self.ik_log = []
        self.move_log = []
        self.family_ready = False

    def now(self):
        return time.time() - self.t0

    def left(self):
        return self.deadline - time.time()

    def views(self):
        a = self.obs['agentview_image'][::-1]
        w = self.obs['robot0_eye_in_hand_image'][::-1]
        return a, w

    def hold(self, phase, detail, n=12):
        a, w = self.views()
        tag = f'[attempt {self.attempt}/{self.max_attempts}] ' if self.attempt else ''
        self.video.frame(a, w, phase, tag + detail, self.step, self.now(), hold=n)

    def _obj_pos(self):
        sim, m = self.env.sim, self.env.sim.model
        return sim.data.body_xpos[m.body_name2id(self.cfg['obj'])].copy()

    def observe(self, detail=None):
        detail = detail or f'capture {self.n_obs} views: third-person + wrist, depth + masks'
        self.hold('OBSERVE', detail)
        perc = MockPerception(self.env, cameras=['agentview'], mode=self.perception,
                              seed=self.seed, depth_scale=0.04, depth_px_sigma=0.015,
                              ext_rot_deg=0.6, ext_trans_m=0.006)
        packets = []
        for _ in range(self.n_obs):
            pkt = None
            for _ in range(6):
                d = perc.capture(self.obs)
                if 'agentview' in d:
                    pkt = d['agentview']
                    break
            if pkt is not None:
                packets.append(pkt)
        self.packets = packets
        self.hold('OBSERVE', f'{len(packets)}/{self.n_obs} views captured')
        return len(packets) > 0

    def think(self):
        self.hold('THINK', 'estimate beliefs: object, container rim, opening radius')
        self.mask_debug = None
        bs = []
        for pkt in self.packets:
            oid = mask_of_body(self.env, pkt, self.cfg['obj'])
            tid = mask_of_body(self.env, pkt, self.cfg['tgt'], max_px='auto')
            b0 = estimate(pkt, oid, tid, table_z=self.table,
                          pos_slack=0.0, z_slack=0.0, width_slack=0.0)
            if b0 is not None:
                bs.append(b0)
                if self.mask_debug is None:
                    self.mask_debug = {'tgt_id': int(tid), 'tgt_px': int((pkt.masks == tid).sum()),
                                      'obj_id': int(oid), 'obj_px': int((pkt.masks == oid).sum()),
                                      'labels': dict(pkt.labels)}
        if not bs:
            return False
        b = bs[0] if len(bs) == 1 else combine_beliefs(bs)
        # The learned landing bias is a *grasp* correction; applying it to the
        # container belief shifted the placement by more than 100 mm in y and is
        # therefore disabled here (see the diagnostic run of 2026-12-03).
        self.beliefs = b
        self.mask_debug = getattr(self, 'mask_debug', None)
        hw = 0.5 * (b.plate_x[1] - b.plate_x[0]) * 1000
        self.hold('THINK', f'beliefs fused from {len(bs)} views; target half-width {hw:.0f} mm')
        return True

    def compose(self, hint='', history=None):
        slug = self.task
        self.hold('COMPOSE', 'LLM writes the Lean family from instruction + beliefs', n=8)
        res = write_family(self.cfg['instruction'], self.beliefs.as_mm(), history=history, hint=hint,
                           timeout=max(20.0, min(240.0, self.left() - 15)))
        out_dir = self.out_dir
        os.makedirs(out_dir, exist_ok=True)
        src = res.get('source') or open(os.path.join('lean', 'Feasible', 'Active.lean')).read()
        with open(os.path.join(out_dir, f'family_{slug}.lean'), 'w') as f:
            f.write(src)
        if res['ok']:
            u = res.get('usage') or {}
            n = int(min(90, 6 + 2 * res['llm_s']))
            self.hold('COMPOSE', f"LLM: {res['llm_s']:.1f}s, {u.get('total_tokens', '?')} tokens"
                      f" -> {len(src.splitlines())} lines", n=n)
            self.hold('VERIFY', f"lake build ok in {res['build_s']:.2f}s (family compiled)", n=12)
            return True
        self.hold('COMPOSE', 'LLM family did not compile; fallback to default family', n=24)
        return True

    def verify(self):
        params = dict(PARAMS)
        params['wsZmin'] = int(1000 * self.table) - 50
        params['wsZmax'] = int(1000 * self.table) + 800
        self.hold('SOLVE', 'search grasp offset / drop / place offset against the family')
        res = solve_search(self.beliefs, params, budget=700, seed=self.seed, filter_fn=self._reachable)
        self.plan, self.rows = res['plan'], res['rows']
        self.hold('SOLVE', f"{res['evals']} candidates, best margin {res['margin']} ({res['seconds']}s)", n=16)
        worst = min(self.rows.items(), key=lambda kv: kv[1])
        self.binding = {'row': worst[0], 'value': worst[1]}
        ok = res['margin'] >= 0
        base = [n for n in SAFETY_ROWS if n in self.rows]
        safe_ok = len(base) == len(SAFETY_ROWS) and all(self.rows[n] >= 0 for n in base)
        self.estimated = bool((not ok) and safe_ok and res['margin'] > -600)
        if self.estimated:
            self.hold('VERIFY', f'estimated: safety rows hold, goal {worst[0]}={worst[1]}', n=18)
        if res['margin'] < -1000:
            self.hold('VERIFY', f"family looks mis-scaled (margin {res['margin']}) "
                      '-> ask for a rewrite', n=18)
        self.hold('VERIFY', f"{'certified' if ok else 'rejected'}: worst row {worst[0]}={worst[1]}", n=18)
        return ok


    @staticmethod
    def _orient_quat(base_quat, yaw, pitch):
        """Target EEF quaternion for a grasp pose, relative to a FIXED base.

        Composing onto the current quaternion made the realised orientation
        depend on the previous attempt (each retry added another yaw).
        """
        rot = _qmul(_qrot([0, 1, 0], np.radians(pitch)),
                    _qrot([0, 0, 1], np.radians(yaw)))
        return _qmul(rot, np.asarray(base_quat, dtype=float))

    def _orient(self, yaw, pitch, az):
        if self.control == 'joint':
            qb = getattr(self, 'base_quat', None)
            R0 = self._eef_R() if qb is None else None
            if R0 is None:
                x, y, z, w = qb
                R0 = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                               [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                               [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
            rot = _qmul(_qrot([0, 1, 0], np.radians(pitch)),
                        _qrot([0, 0, 1], np.radians(yaw)))
            R_t = np.array([[1-2*(rot[1]**2+rot[2]**2), 2*(rot[0]*rot[1]-rot[2]*rot[3]), 2*(rot[0]*rot[2]+rot[1]*rot[3])],
                            [2*(rot[0]*rot[1]+rot[2]*rot[3]), 1-2*(rot[0]**2+rot[2]**2), 2*(rot[1]*rot[2]-rot[0]*rot[3])],
                            [2*(rot[0]*rot[2]-rot[1]*rot[3]), 2*(rot[1]*rot[2]+rot[0]*rot[3]), 1-2*(rot[0]**2+rot[1]**2)]]) @ R0
            p = np.asarray(self.obs['robot0_eef_pos'], dtype=float)
            self._move_joint(p[0], p[1], p[2], -1.0, 'orient (ik)', R_t=R_t)
            return True
        q0 = np.asarray(getattr(self, 'base_quat', None) if getattr(self, 'base_quat', None) is not None
                       else self.obs['robot0_eef_quat'], dtype=float)
        q_t = self._orient_quat(q0, yaw, pitch)
        for i in range(90):
            qc = np.asarray(self.obs['robot0_eef_quat'], dtype=float)
            axis, ang = _qaxis(_qmul(q_t, _qconj(qc)))
            if ang < 0.05:
                return True
            r = np.clip(axis * (ang / 0.5), -1.0, 1.0)
            self._step(np.array([0, 0, 0, r[0], r[1], r[2], -1.0]), 'orient gripper')
        return False

    def execute(self):
        self.hold('EXECUTE', 'send certified targets', n=6)
        plan = self.plan
        g = np.array([plan['graspX'], plan['graspY'], plan['graspZ']]) / 1000.0
        lift = plan['liftZ'] / 1000.0
        p = np.array([plan['placeX'], plan['placeY'], plan['placeZ']]) / 1000.0
        yaw = int(plan.get('graspYaw', 0))
        pitch = int(plan.get('graspPitch', 0))
        az = int(plan.get('approachAz', 0))
        self._orient(yaw, pitch, az)
        d = np.array([np.cos(np.radians(az)), np.sin(np.radians(az)), 0.0])
        top_hi = self.beliefs.bowl_z[1] if self.beliefs else 0.0
        if pitch < 30:
            hover = max(g[2] + 0.04, top_hi + 0.03, self.table + 0.03)
            self._move(g[0], g[1], hover, -1.0, 'hover for pre-grasp check')
            aligned = False
            for it in range(3):
                ok, off, delta = self._precheck_grasp()
                self.hold('EXECUTE', f'pre-grasp servo {it+1}/3: object {off*1000:.0f} mm off axis', n=12)
                if ok:
                    aligned = True
                    break
                g[0] += delta[0]
                g[1] += delta[1]
                self._move(g[0], g[1], hover, -1.0, 'servo above object')
            if not aligned:
                self.grasped = False
                self.hold('EXECUTE', 'pre-grasp servo failed: do not close', n=14)
                return
            self._move(g[0], g[1], g[2], -1.0, 'descend to grasp (servoed)')
            self._grip(1.0, 20, 'close gripper')
            self.grasped = float(np.min(np.abs(np.asarray(self.obs['robot0_gripper_qpos'])))) > 0.004
            if not self.grasped:
                self.hold('EXECUTE', 'grasp failed: abort transport', n=14)
                return
            self._move(g[0], g[1], lift, 1.0, 'lift')
        else:
            ok_side, _ = self._side_grasp(g, d)
            if not ok_side:
                self.grasped = False
                return
            self._move(g[0], g[1], g[2], -1.0, 'side approach')
            self._grip(1.0, 20, 'close gripper')
            self.grasped = float(np.min(np.abs(np.asarray(self.obs['robot0_gripper_qpos'])))) > 0.004
            if not self.grasped:
                self.hold('EXECUTE', 'grasp failed: abort transport', n=14)
                return
            self._move(g[0] - d[0] * 0.08, g[1] - d[1] * 0.08, g[2], 1.0, 'side retreat')
            self._move(g[0], g[1], lift, 1.0, 'lift')
        self._move(p[0], p[1], lift, 1.0, 'transport over target')
        self.transport_eef = [round(float(v) * 1000, 1) for v in np.asarray(self.obs['robot0_eef_pos'])]
        self.transport_obj = [round(float(v) * 1000, 1) for v in self._obj_pos()]
        ok_pre, info = self._preplace_check(p)
        self.preplace = {'ok': bool(ok_pre), **info}
        self.hold('EXECUTE', f"pre-place: {info.get('reason', 'offset ' + str(info.get('offset_mm')) + ' mm')}", n=14)
        if not ok_pre:
            self._move(p[0], p[1], lift, 1.0, 'retreat (pre-place failed)')
            return
        self._move(p[0], p[1], p[2], 1.0, 'lower into target')
        self._grip(-1.0, 20, 'release')
        self._move(p[0], p[1], lift, -1.0, 'retreat')
        self._after_grasp(p)

    def _after_grasp(self, p):
        final = self._obj_pos()
        if self.grasped and np.linalg.norm(final[:2] - self.obj_before[:2]) > 0.02:
            self.calib = calib.update(self.calib, final[0] - p[0], final[1] - p[1])
            self.hold('EXECUTE', f"landing bias ({final[0]-p[0]:+.3f},{final[1]-p[1]:+.3f}) m recorded", n=10)




    @staticmethod
    def _project(pkt, pts):
        R, t = pkt.T_wc[:3, :3], pkt.T_wc[:3, 3]
        pts = np.atleast_2d(np.asarray(pts, dtype=float))
        pc = (pts - t) @ R
        z = -pc[:, 2]
        u = pkt.K[0, 0] * pc[:, 0] / z + pkt.K[0, 2]
        v = pkt.K[1, 2] - pkt.K[1, 1] * pc[:, 1] / z
        return np.stack([u, v], axis=1)


    @staticmethod
    def _preplace_verdict(inside, near, obj_bottom, rim_z):
        above = obj_bottom > rim_z - 0.02
        ok = (inside or near < 0.05) and above
        why = 'ok' if ok else ('too low' if not above else 'outside')
        return ok, why, {'inside_hull': bool(inside), 'near_mm': round(near * 1000, 1),
                         'obj_bottom_mm': round(obj_bottom * 1000, 1), 'rim_mm': round(rim_z * 1000, 1)}

    def _preplace_check(self, p):
        """Confirm the container under the gripper from the third person view.

        The object in the gripper occludes the opening in the wrist view, so the
        container is measured in the agentview instead: the object's centre must
        fall inside the convex hull of the container's pixels (a point above the
        opening projects into the hole, which the hull covers), and the object's
        lowest point must stay above the container's rim.
        """
        from perception.mock import unproject
        perc = MockPerception(self.env, cameras=['agentview'], mode=self.perception,
                              seed=self.seed, depth_scale=0.04, depth_px_sigma=0.015,
                              ext_rot_deg=0.6, ext_trans_m=0.006)
        pkt = None
        for _ in range(3):
            pkt = perc.capture(self.obs).get('agentview')
            if pkt is not None:
                break
        if pkt is None:
            return False, {'reason': 'no view'}
        labels = getattr(pkt, 'labels', {}) or {}
        tgt_ids = [i for i, n in labels.items() if n == self.cfg['tgt']]
        obj_ids = [i for i, n in labels.items() if n == self.cfg['obj']]
        if not tgt_ids or not obj_ids:
            # fall back to the wrist measurement when the segmenter is blind here
            return self._preplace_check_wrist(p)
        cpts, cuv = [], []
        for i in tgt_ids:
            vv, uu = np.where(pkt.masks == i)
            if len(uu) < 30:
                continue
            cpts.append(unproject(pkt, np.stack([uu, vv], axis=1)))
            cuv.append(np.stack([uu, vv], axis=1))
        opts = []
        ouv = []
        for i in obj_ids:
            vv, uu = np.where(pkt.masks == i)
            if len(uu) < 30:
                continue
            opts.append(unproject(pkt, np.stack([uu, vv], axis=1)))
            ouv.append(np.stack([uu, vv], axis=1))
        if not cpts or not opts:
            return self._preplace_check_wrist(p)
        cpts = np.concatenate(cpts); cuv = np.concatenate(cuv)
        opts = np.concatenate(opts); ouv = np.concatenate(ouv)
        # container hull in the image
        hull = cv2.convexHull(cuv.astype(np.int32))
        ouv_pts = ouv[::max(1, len(ouv) // 400)].astype(np.int32)
        inside = any(cv2.pointPolygonTest(hull, (float(u), float(v)), False) >= 0
                     for u, v in ouv_pts)
        # 3D proximity: the object hovers above the opening even when its pixels
        # are disjoint from the container mask
        oc = opts[:, :2].mean(axis=0)
        near = float(np.min(np.linalg.norm(cpts[:, :2] - oc, axis=1)))
        obj_bottom = float(np.percentile(opts[:, 2], 10))
        rim_z = float(np.percentile(cpts[:, 2], 95))
        ok, why, extra = self._preplace_verdict(inside, near, obj_bottom, rim_z)
        return ok, {'reason': why, **extra,
                    'n_tgt': int(len(cpts)), 'n_obj': int(len(opts))}

    def _preplace_check_wrist(self, p):
        from perception.mock import unproject
        perc = MockPerception(self.env, cameras=['robot0_eye_in_hand'], mode=self.perception,
                              seed=self.seed, depth_scale=0.04, depth_px_sigma=0.015,
                              ext_rot_deg=0.6, ext_trans_m=0.006)
        pkt = None
        for _ in range(3):
            pkt = perc.capture(self.obs).get('robot0_eye_in_hand')
            if pkt is not None:
                break
        if pkt is None:
            return False, {'reason': 'no view'}
        labels = getattr(pkt, 'labels', {}) or {}
        ids = [i for i, n in labels.items() if n == self.cfg['tgt']]
        if not ids:
            return False, {'reason': 'target mask missing'}
        vs, us = [], []
        for i in ids:
            v, u = np.where(pkt.masks == i)
            vs.append(v); us.append(u)
        uv = np.stack([np.concatenate(us), np.concatenate(vs)], axis=1)
        if len(uv) < 30:
            return False, {'reason': 'mask too small'}
        pts = unproject(pkt, uv)
        near = pts[(np.abs(pts[:, 0] - p[0]) < 0.15) & (np.abs(pts[:, 1] - p[1]) < 0.15)]
        if len(near) < 10:
            return False, {'reason': 'target not under gripper'}
        off = float(np.linalg.norm(near[:, :2].mean(axis=0) - np.array(p[:2])))
        ok = off < 0.06
        return ok, {'reason': 'ok' if ok else 'offset', 'offset_mm': round(off * 1000, 1),
                    'n_rim': int(len(near))}

    def _reachable(self, plan):
        home = getattr(self, 'eef_home', None)
        if home is None:
            return True
        pts = [(plan['graspX'], plan['graspY'], plan['graspZ']),
               (plan['graspX'], plan['graspY'], plan['liftZ']),
               (plan['placeX'], plan['placeY'], plan['placeZ'])]
        for x, y, z in pts:
            dist = float(np.linalg.norm(np.array([x, y, z]) / 1000.0 - home))
            if dist < 0.05 or dist > 0.92:
                return False
        return True


    def _eef_R(self):
        x, y, z, w = np.asarray(self.obs['robot0_eef_quat'], dtype=float)
        return np.array([
            [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
            [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
            [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]])

    def _step_joint(self, dq, grip, detail):
        self.obs, _, done, _ = self.env.step(np.concatenate([np.asarray(dq, dtype=float), [grip]]))
        self.step += 1
        a, w = self.views()
        self.video.frame(a, w, 'EXECUTE', detail, self.step, self.now())
        return done

    def _move_joint(self, x, y, z, gripper, detail, R_t=None):
        p_t = np.array([x, y, z], dtype=float)
        q0 = np.asarray(self.obs['robot0_joint_pos'], dtype=float).copy()
        R = R_t if R_t is not None else self._eef_R()
        q_t, perr, oerr = solve_ik(self.env, p_t, R, q0)
        if perr > 0.005 or oerr > 0.10:
            self.ik_log.append({'move': detail, 'ik': 'fail', 'perr_mm': round(perr*1000,1), 'oerr': round(oerr,3)})
            raise RuntimeError('ik failed for ' + detail)
        best = 1e9
        for _ in range(300):
            q_now = np.asarray(self.obs['robot0_joint_pos'], dtype=float)
            dq = np.clip(q_t - q_now, -0.5, 0.5)
            if self._step_joint(dq, gripper, detail):
                break
            e = float(np.linalg.norm(p_t - np.asarray(self.obs['robot0_eef_pos'])))
            best = min(best, e)
            if e < 0.01:
                break
        err = float(np.linalg.norm(p_t - np.asarray(self.obs['robot0_eef_pos'])))
        self.ik_log.append({'move': detail, 'ik': 'ok', 'err_mm': round(err*1000,1), 'best_mm': round(best*1000,1)})
        if min(err, best) >= 0.02:
            raise RuntimeError('move not reached: ' + detail)
        return True


    def _gt_container(self):
        name = self.cfg['tgt']
        m = self.env.env.sim.model
        bid = m.body_name2id(name)
        gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == bid]
        if not gs:
            return None
        xy = np.mean([self.env.env.sim.data.geom_xpos[g][:2] for g in gs], axis=0) * 1000
        return [round(float(xy[0]), 1), round(float(xy[1]), 1)]

    def _measure_object(self):
        from perception.mock import unproject
        perc = MockPerception(self.env, cameras=['robot0_eye_in_hand'], mode=self.perception,
                              seed=self.seed)
        for _ in range(3):
            pkt = perc.capture(self.obs).get('robot0_eye_in_hand')
            if pkt is None:
                continue
            oid = mask_of_body(self.env, pkt, self.cfg['obj'])
            vv, uu = np.where(pkt.masks == oid)
            if len(uu) < 10:
                continue
            pts = unproject(pkt, np.stack([uu, vv], axis=1))
            c = pts.mean(axis=0)
            xy = pts[:, :2] - pts[:, :2].mean(axis=0)
            cov = xy.T @ xy
            w, v = np.linalg.eigh(cov)
            axis = v[:, np.argmax(w)]
            return c, axis / np.linalg.norm(axis)
        return None, None

    def _approach_dir(self, place):
        from leap.checker import PARAMS
        bounds = {'x': (PARAMS['wsXmin'] / 1000.0, PARAMS['wsXmax'] / 1000.0),
                  'y': (PARAMS['wsYmin'] / 1000.0, PARAMS['wsYmax'] / 1000.0)}
        obj = np.array([self.beliefs.bowl_x[0], self.beliefs.bowl_y[0]])
        to_place = place[:2] - obj
        n = np.linalg.norm(to_place)
        to_place = to_place / n if n > 1e-6 else np.zeros(2)
        best = None
        for d in (np.array([1.0, 0]), np.array([-1.0, 0]), np.array([0, 1.0]), np.array([0, -1.0])):
            t = np.inf
            for k, ax in enumerate('xy'):
                if d[k] > 0:
                    t = min(t, bounds[ax][1] - obj[k])
                elif d[k] < 0:
                    t = min(t, obj[k] - bounds[ax][0])
            penalty = 0.3 if float(d @ to_place) > 0.7 else 0.0
            score = t - penalty
            if best is None or score > best[0]:
                best = (score, np.array([d[0], d[1], 0.0]))
        return best[1]

    def _side_grasp(self, g, a):
        for it in range(3):
            pre = g - a * 0.08
            self._move(pre[0], pre[1], pre[2], -1.0, 'side pre-grasp')
            c, axis = self._measure_object()
            if c is None:
                self.hold('EXECUTE', 'side check: object not visible', n=12)
                return False, axis
            e = c - g
            self.hold('EXECUTE', f'side servo {it+1}/3: offset {np.linalg.norm(e)*1000:.0f} mm', n=12)
            if np.linalg.norm(e) < 0.012:
                break
            g[:] = g + e
        return True, axis

    def _precheck_grasp(self):
        from perception.mock import unproject
        perc = MockPerception(self.env, cameras=['robot0_eye_in_hand'], mode=self.perception,
                              seed=self.seed)
        for _ in range(3):
            pkt = perc.capture(self.obs).get('robot0_eye_in_hand')
            if pkt is None:
                continue
            oid = mask_of_body(self.env, pkt, self.cfg['obj'])
            vv, uu = np.where(pkt.masks == oid)
            if len(uu) < 10:
                continue
            c = unproject(pkt, np.stack([uu, vv], axis=1)).mean(axis=0)
            eef = np.asarray(self.obs['robot0_eef_pos'])
            off = float(np.linalg.norm(c[:2] - eef[:2]))
            return off < 0.02, off, (c[0] - eef[0], c[1] - eef[1])
        return False, 9.99, (0.0, 0.0)

    def _step(self, action, detail):
        self.obs, _, done, _ = self.env.step(action)
        self.step += 1
        a, w = self.views()
        self.video.frame(a, w, 'EXECUTE', detail, self.step, self.now())
        return done

    def _move(self, x, y, z, gripper, detail, tol=0.01, max_iters=110):
        if self.control == 'joint':
            return self._move_joint(x, y, z, gripper, detail)
        target = np.array([x, y, z])
        self.ik_log.append({'move': detail, 'ik': 'advisory', 'q': None}) 
        best, stale, done = 1e9, 0, False
        for _ in range(max_iters):
            eef = np.asarray(self.obs['robot0_eef_pos'])
            d = np.clip((target - eef) / 0.05, -1.0, 1.0)
            if self._step(np.array([d[0], d[1], d[2], 0, 0, 0, gripper]), detail):
                done = True
                break
            e = float(np.linalg.norm(target - np.asarray(self.obs['robot0_eef_pos'])))
            if e < tol:
                break
            if e < best - 0.0005:
                best, stale = e, 0
            else:
                stale += 1
            if stale > 30:
                break
        if not hasattr(self, 'move_log'):
            self.move_log = []
        eef = np.asarray(self.obs['robot0_eef_pos'])
        err = float(np.linalg.norm(target - eef))
        self.move_log.append({'move': detail, 'done': bool(done), 'stalled': bool(stale > 30),
                              'err_mm': round(err * 1000, 1)})
        self.ik_log.append({'move': detail, 'ik': 'ok', 'err_mm': round(err * 1000, 1)})
        soft = any(k in detail for k in ('grasp', 'servo', 'side'))
        if err > (0.045 if soft else 0.025):
            raise RuntimeError('move not reached: ' + detail + ' (%.1f mm)' % (err * 1000))

    def _grip(self, v, n, detail):
        if self.control == 'joint':
            q = np.asarray(self.obs['robot0_joint_pos'], dtype=float).copy()
            for _ in range(n):
                self._step_joint(q, v, detail)
            return
        for _ in range(n):
            self._step(np.array([0, 0, 0, 0, 0, 0, v]), detail)

    def run(self):
        self.obs = self.env.reset()
        for _ in range(5):
            self.obs, _, _, _ = self.env.step(np.array([0, 0, 0, 0, 0, 0, -1.0]))
        self.obj_before = self._obj_pos()
        self.eef_home = np.asarray(self.obs['robot0_eef_pos']).copy()
        self.base_quat = np.asarray(self.obs['robot0_eef_quat'], dtype=float).copy()
        self.hold('OBSERVE', 'reset scene, settle 5 steps', n=8)
        history = []
        hint = ''
        mode = 'rewrite'
        for attempt in range(1, self.max_attempts + 1):
            if self.left() < 25:
                break
            self.attempt = attempt
            certified = False
            err = None
            try:
                if self.observe() and self.think():
                    if mode == 'resolve' and self.family_ready:
                        self.hold('COMPOSE', 'reuse current family (agent chose resolve)', n=8)
                    else:
                        self.compose(hint, history)
                        self.family_ready = True
                    certified = self.verify()
            except Exception as e:
                err = f'{type(e).__name__}: {str(e)[:160]}'
                self.hold('RECOVER', 'error: ' + err[:70], n=20)
            outcome = {'attempt': attempt, 'certified': bool(certified), 'success': False,
                       'grasped': None, 'obj_moved': None,
                       'binding': getattr(self, 'binding', None),
                       'estimated': bool(getattr(self, 'estimated', False)),
                       'mask': getattr(self, 'mask_debug', None),
                       'worst_row': min(self.rows.values()) if self.rows else None}
            if certified or getattr(self, 'estimated', False):
                try:
                    self.execute()
                except Exception as e:
                    outcome['error'] = f'execute {type(e).__name__}: {str(e)[:120]}'
                final = self._obj_pos()
                success = bool(self.env.check_success())
                outcome['success'] = success
                outcome['grasped'] = getattr(self, 'grasped', None)
                outcome['obj_moved'] = bool(np.linalg.norm(final[:2] - self.obj_before[:2]) > 0.02)
                if success:
                    print(json.dumps({'attempt': attempt,
                                      'beliefs': self.beliefs.as_mm() if self.beliefs else None,
                                      'plan': self.plan,
                                      'margin': min(self.rows.values()) if self.rows else None}), flush=True)
                    print(json.dumps({**{k: outcome[k] for k in outcome if k != 'rows'},
                                      'moves': getattr(self, 'move_log', None),
                                      'preplace': getattr(self, 'preplace', None),
                                      'ik': getattr(self, 'ik_log', None),
                                      'transport_eef': getattr(self, 'transport_eef', None),
                                      'transport_obj': getattr(self, 'transport_obj', None),
                                      'container_gt': self._gt_container()}), flush=True)
                    self.hold('DONE', f'attempt {attempt}/{self.max_attempts}: task success', n=30)
                    return {'success': True, 'steps': self.step, 'attempts': attempt,
                            'grasped': outcome['grasped'], 'rows': self.rows, 'calib': self.calib}
            if err:
                outcome['error'] = err
            print(json.dumps({'attempt': attempt,
                              'beliefs': self.beliefs.as_mm() if self.beliefs else None,
                              'plan': self.plan,
                              'margin': min(self.rows.values()) if self.rows else None}), flush=True)
            print(json.dumps({**{k: outcome[k] for k in outcome if k != 'rows'},
                              'moves': getattr(self, 'move_log', None),
                              'mask': getattr(self, 'mask_debug', None),
                              'preplace': getattr(self, 'preplace', None),
                              'ik': getattr(self, 'ik_log', None),
                              'transport_eef': getattr(self, 'transport_eef', None),
                              'transport_obj': getattr(self, 'transport_obj', None),
                              'container_gt': self._gt_container()}), flush=True)
            history.append(outcome)
            remaining = self.max_attempts - attempt
            if remaining <= 0:
                break
            d = decide(self.cfg['instruction'], history, remaining,
                       timeout=max(15.0, min(120.0, self.left() - 10)))
            mode = d['action']
            self.hold('DECIDE', f"{mode} (remaining {remaining}): {d['reason'][:70]}", n=24)
            if mode == 'stop':
                self.hold('DONE', f'agent stopped after {attempt} attempts', n=30)
                return {'success': False, 'steps': self.step, 'attempts': attempt,
                        'stopped': True, 'rows': self.rows}
            hint = d['hint']
        self.hold('DONE', 'budget or time wall reached', n=30)
        return {'success': False, 'steps': self.step, 'attempts': attempt, 'rows': self.rows,
                'stopped_by': 'budget'}
