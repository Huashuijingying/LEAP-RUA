"""Unit tests for the deterministic parts of the planner."""
import numpy as np
from leap.beliefs import Beliefs
from leap.run_episode import build_plan


def _beliefs(obj_bottom):
    return Beliefs(
        bowl_x=(-0.10, -0.09), bowl_y=(-0.22, -0.21), bowl_z=(0.03, 0.035),
        bowl_w=(0.04, 0.045), bowl_m=(0.09, 0.11), mu=(0.45, 0.55),
        plate_x=(0.0, 0.01), plate_y=(0.25, 0.26), plate_z=(0.15, 0.155),
        table_z=(0.0, 0.001), rim_r=(0.07, 0.08), rim_d=(0.05, 0.06),
        floor_z=(0.0, 0.001), obj_wx=(0.04, 0.05), obj_wy=(0.03, 0.04),
        obj_yaw=(0.0, 5.0), obj_bottom=obj_bottom)


def test_lift_clears_the_object_bottom():
    b = _beliefs((0.01, 0.012))
    p = build_plan(b, dz=-0.01)
    grasp = p['graspZ']
    bottom = 11.0
    rim = 155.0
    assert p['liftZ'] - (grasp - bottom) >= rim + 30, p


def test_tall_object_lifts_higher_than_short_one():
    short = build_plan(_beliefs((0.014, 0.016)), dz=-0.01)
    tall = build_plan(_beliefs((0.000, 0.002)), dz=-0.01)
    assert tall['liftZ'] > short['liftZ']
