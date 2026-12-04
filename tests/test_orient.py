"""The grasp orientation must be absolute, not accumulated per attempt."""
import numpy as np
from harness.agent import Harness, _qaxis, _qconj, _qmul


BASE = np.array([0.0, -1.0, 0.0, 1.0]) / np.sqrt(2.0)


def _angle(qa, qb):
    qa = np.asarray(qa, float); qa = qa / np.linalg.norm(qa)
    qb = np.asarray(qb, float); qb = qb / np.linalg.norm(qb)
    _, ang = _qaxis(_qmul(qa, _qconj(qb)))
    return float(ang)


def test_zero_yaw_is_the_base_orientation():
    q = Harness._orient_quat(BASE, 0, 0)
    assert _angle(q, BASE) < 1e-6


def test_same_arguments_are_history_independent():
    q1 = Harness._orient_quat(BASE, 90, 0)
    q2 = Harness._orient_quat(BASE, 90, 0)
    assert _angle(q1, q2) < 1e-9


def test_retries_do_not_add_another_yaw():
    q90 = Harness._orient_quat(BASE, 90, 0)
    # the old (buggy) behaviour composed onto the current pose, which would
    # give 180 after two attempts; the absolute form must stay at 90
    q_again = Harness._orient_quat(BASE, 90, 0)
    assert _angle(q90, q_again) < 1e-9
    accumulated = _qmul(_qrot_like(90), q90)
    assert _angle(accumulated, q90) > np.radians(80)


def _qrot_like(deg):
    from harness.agent import _qrot
    return _qrot([0, 0, 1], np.radians(deg))


def test_yaw_changes_the_orientation():
    q0 = Harness._orient_quat(BASE, 0, 0)
    q180 = Harness._orient_quat(BASE, 180, 0)
    assert abs(_angle(q0, q180) - np.pi) < 1e-3
