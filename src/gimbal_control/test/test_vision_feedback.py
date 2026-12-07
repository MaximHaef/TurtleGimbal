import numpy as np
import pytest

from gimbal_control.vision_feedback import VisionFeedback

J_MOTOR = np.array([[21.8, 1.5], [2.0, -11.4]])     # px per motor deg (calibration of 2026-12-05, rounded)
SIGNS = (1.0, -1.0)
J_JOINT = J_MOTOR * np.array(SIGNS)
DT = 0.02


def closed_loop(fb, wanted_deg, seconds, frame_period=1 / 15, latency=0.1):
    """The camera needs `wanted_deg` (yaw, pitch joint deg) more correction. Frames are exposed every
    frame_period and delivered `latency` later; each shows the error left at its exposure time."""
    log, pending = [], []
    applied, next_frame = np.zeros(2), 0.0
    for k in range(int(seconds / DT)):
        now = k * DT
        if now >= next_frame:
            pending.append((now, J_JOINT @ (applied - wanted_deg)))   # applying d moves the tag by J d
            next_frame += frame_period
        while pending and pending[0][0] + latency <= now:
            stamp, e = pending.pop(0)
            fb.on_tag(stamp, e)
        applied = applied + np.degrees(fb.rates(now, DT)) * DT
        log.append(applied.copy())
    return np.array(log)


def test_centres_the_tag_without_overshoot_despite_the_camera_latency():
    wanted = np.array([4.0, -2.0])
    a = closed_loop(VisionFeedback(J_MOTOR, SIGNS, gain=0.2), wanted, 4.0)
    assert np.hypot(*(J_JOINT @ (a[-1] - wanted))) < 12.0               # tag left within the deadband
    assert np.all(np.abs(a) <= np.abs(wanted) * 1.02 + 1e-9)          # no overshoot
    t63 = np.argmax(np.abs(a[:, 0]) >= 0.63 * 4.0) * DT
    assert 0.35 < t63 < 0.9                                            # about 0.5 s + latency


def test_deadband_lost_tag_and_rate_limit():
    fb = VisionFeedback(J_MOTOR, SIGNS, gain=0.2, deadband=12.0, max_rate=np.radians(30))
    fb.on_tag(0.0, (8.0, -6.0))                                      # 10 px: inside the deadband
    assert np.all(fb.rates(0.0, DT) == 0.0)
    fb.on_tag(0.02, (400.0, 0.0))                                    # far off: limited to 30 deg/s
    r = fb.rates(0.04, DT)
    assert np.max(np.abs(r)) == pytest.approx(np.radians(30))
    fb.rates(0.06, DT)
    applied = fb.applied.copy()
    fb.on_tag(0.07, None)                                            # tag lost: stop, keep what was applied
    assert np.all(fb.rates(0.08, DT) == 0.0)
    np.testing.assert_array_equal(fb.applied, applied)


def test_direction_follows_the_calibration():
    fb = VisionFeedback(J_MOTOR, SIGNS, gain=0.2, deadband=0.0)
    fb.on_tag(0.0, (50.0, 0.0))                                      # tag right of centre
    r = fb.rates(0.0, DT)
    # the correction moves the tag by J_joint @ r: back to the left (dx < 0)
    assert (J_JOINT @ r)[0] < 0


def test_rejects_a_singular_calibration():
    with pytest.raises(ValueError):
        VisionFeedback([[1.0, 2.0], [2.0, 4.0]], SIGNS)
