"""Unit tests for the pre-place verdict."""
from harness.agent import Harness


def test_above_and_close_is_ok():
    ok, why, info = Harness._preplace_verdict(True, 0.01, 0.20, 0.15)
    assert ok and why == 'ok', why


def test_low_object_is_rejected():
    ok, why, _ = Harness._preplace_verdict(True, 0.01, 0.10, 0.15)
    assert not ok and why == 'too low'


def test_far_object_is_rejected():
    ok, why, _ = Harness._preplace_verdict(False, 0.20, 0.30, 0.15)
    assert not ok and why == 'outside'


def test_disjoint_pixels_but_close_in_3d_is_ok():
    ok, why, _ = Harness._preplace_verdict(False, 0.02, 0.30, 0.15)
    assert ok, why
