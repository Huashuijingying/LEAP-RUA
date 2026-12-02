"""Numerical IK for the 7-DoF arm, using only MuJoCo forward kinematics."""
import numpy as np


def _fk(env, q, site_id):
    sim = env.env.sim
    data = sim.data
    old = data.qpos[:].copy()
    data.qpos[:7] = q
    sim.forward()
    p = data.site_xpos[site_id].copy()
    R = data.site_xmat[site_id].reshape(3, 3).copy()
    data.qpos[:] = old
    sim.forward()
    return p, R


def _rotvec(R):
    ang = np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
    if ang < 1e-8:
        return np.zeros(3), 0.0
    ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2.0 * np.sin(ang))
    return ax * ang, ang


def solve_ik(env, p_t, R_t, q0, site_id=8, iters=120, lam=1e-3, tol_p=0.002, tol_r=0.03):
    q = np.asarray(q0, dtype=float).copy()
    q = np.clip(q, -2.8, 2.8)
    perr, oerr = 1e9, 1e9
    for _ in range(iters):
        p, R = _fk(env, q, site_id)
        ep = np.asarray(p_t) - p
        er, oerr = _rotvec(np.asarray(R_t) @ R.T)
        perr = float(np.linalg.norm(ep))
        if perr < tol_p and oerr < tol_r:
            break
        e = np.concatenate([ep, er])
        J = np.zeros((6, 7))
        for j in range(7):
            dq = np.zeros(7); dq[j] = 1e-4
            p2, R2 = _fk(env, q + dq, site_id)
            J[:3, j] = (p2 - p) / 1e-4
            w, _ = _rotvec(R2 @ R.T)
            J[3:, j] = w / 1e-4
        dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)
        q = np.clip(q + np.clip(dq, -0.15, 0.15), -2.9, 2.9)
    p, R = _fk(env, q, site_id)
    perr = float(np.linalg.norm(np.asarray(p_t) - p))
    _, oerr = _rotvec(np.asarray(R_t) @ R.T)
    return q, perr, float(oerr)
