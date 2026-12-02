"""Turn a certified plan into OSC waypoints and run it once."""
import numpy as np


class Runner:
    def __init__(self, env):
        self.env = env
        self.obs = None
        self.steps = 0
        self.done = False

    def reset(self):
        self.obs = self.env.reset()
        self.steps = 0
        return self.obs

    def step(self, action):
        if self.done:
            return
        try:
            self.obs, _, done, _ = self.env.step(action)
        except ValueError:
            self.done = True
            return
        self.steps += 1
        if done:
            self.done = True

    def move_to(self, target, gripper=-1.0, tol=0.01, max_iters=120):
        target = np.asarray(target, dtype=float)
        for _ in range(max_iters):
            eef = np.asarray(self.obs['robot0_eef_pos'], dtype=float)
            # OSC actions are normalised: 1.0 == input_max (0.05 m) per step
            delta = np.clip((target - eef) / 0.05, -1.0, 1.0)
            act = np.array([delta[0], delta[1], delta[2], 0.0, 0.0, 0.0, gripper])
            self.step(act)
            if np.linalg.norm(target - np.asarray(self.obs['robot0_eef_pos'])) < tol:
                return True
        return False

    def grip(self, value, n=15):
        for _ in range(n):
            self.step(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, value]))

    def fingers_blocked(self, thresh=0.004):
        """True when the fingers did not close all the way: something is between them."""
        q = np.abs(np.asarray(self.obs['robot0_gripper_qpos'], dtype=float))
        return bool(q.min() > thresh), q.tolist()

    def try_grasp(self, plan):
        g = np.array([plan['graspX'], plan['graspY'], plan['graspZ']]) / 1000.0
        lift = plan['liftZ'] / 1000.0
        self.move_to([g[0], g[1], lift], gripper=-1.0)
        self.move_to(g, gripper=-1.0, tol=0.006)
        self.grip(1.0, n=20)
        ok, q = self.fingers_blocked()
        return ok, q

    def deliver(self, plan):
        g = np.array([plan['graspX'], plan['graspY'], plan['graspZ']]) / 1000.0
        p = np.array([plan['placeX'], plan['placeY'], plan['placeZ']]) / 1000.0
        lift = plan['liftZ'] / 1000.0
        self.move_to([g[0], g[1], lift], gripper=1.0)
        self.move_to([p[0], p[1], lift], gripper=1.0)
        self.move_to(p, gripper=1.0, tol=0.008)
        self.grip(-1.0, n=20)
        self.move_to([p[0], p[1], lift], gripper=-1.0)
