"""Integration: the pre-place check accepts a butter held above the basket."""
import numpy as np
import pytest
from libero.libero.envs import OffScreenRenderEnv
from harness.agent import Harness
from harness.render import Video
from harness.tasks import TASKS, path


@pytest.mark.skip(reason='needs a live scene; covered by the episode runs')
def test_preplace_accepts_object_above_basket():
    cfg = dict(TASKS['butter_in_basket']); cfg['name'] = 'butter_in_basket'
    env = OffScreenRenderEnv(bddl_file_name=path('butter_in_basket'),
                             camera_names=['agentview', 'robot0_eye_in_hand'],
                             camera_heights=256, camera_widths=256,
                             camera_depths=True, camera_segmentations='instance')
    h = Harness(env, Video('/tmp/preplace.mp4'), task=cfg)
    h.obs = env.reset()
    for _ in range(5):
        h.obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, -1.0]))
    m = env.sim.model
    bid = m.body_name2id('basket_1_main')
    gc = np.mean([env.sim.data.geom_xpos[g][:2] for g in range(m.ngeom) if m.geom_bodyid[g] == bid], axis=0)
    bid_o = m.body_name2id('butter_1_main')
    ob = env.sim.data.body_xpos[bid_o]
    try:
        # put the object just above the opening (the check under test is the
        # perception step, not the grasp)
        j = m.body_jntadr[bid_o]
        q = env.sim.data.qpos.copy()
        q[j:j + 3] = [gc[0], gc[1], 0.22]
        env.sim.data.qpos[:] = q
        env.sim.data.qvel[:] = 0.0
        env.sim.forward()
        ok, info = h._preplace_check([gc[0], gc[1], 0.24])
        print('CHECK', info)
        assert ok, info
    finally:
        env.close()
