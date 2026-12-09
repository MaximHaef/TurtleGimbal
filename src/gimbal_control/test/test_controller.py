import numpy as np
import pytest

from gimbal_control.controller import FEEDBACK_ONLY, PREDICTION_ASSISTED, ControlConfig, Controller
from gimbal_control.kinematics import GimbalKinematics, damped_pinv, rot_z
from gimbal_control.lookahead import Lookahead

DT = 0.02
R_GB = rot_z(np.radians(-90.0)).T        # the gimbal mounting on the robot (Paper_changes.md §8)


def config(**kw):
    base = dict(R_GB=R_GB, q_limit=np.radians([45, 30, 20]), rate_limit=np.radians(60),
                follow_limit=np.radians(10), actuation_delay=[0.05, 0.04, 0.04],
                damping=0.0)    # exact inverse: J is regular at these angles
    base.update(kw)
    return ControlConfig(**base)


def constant_prediction(t_k, omega_B, f=20, dt=0.01, m=4):
    c = np.broadcast_to(np.asarray(omega_B, dtype=float), (m, f, 3)).copy()
    return Lookahead(t_k, dt, c, np.full(3, 1e-6), 0.01, 0.0)


def ramp_prediction(t_k, slope_B, f=20, dt=0.01, m=4):
    """All candidates: omega_B(t) = slope_B * (t - t_k)."""
    steps = (np.arange(1, f + 1) * dt)[:, None] * np.asarray(slope_B, dtype=float)
    return Lookahead(t_k, dt, np.broadcast_to(steps, (m, f, 3)).copy(), np.full(3, 1e-6), 0.01, 0.0)


def test_feedback_only_cancels_the_live_base_rate_like_imu_stab():
    ctl = Controller(config(), np.zeros(3))
    w_B = np.array([0.0, 0.0, 0.3])                               # base turns left
    sig = ctl.step(10.0, DT, FEEDBACK_ONLY, (9.995, w_B), None, np.zeros(3))
    assert sig.imu_valid and not sig.prediction_used
    np.testing.assert_allclose(sig.q_dot_cmd, [-0.3, 0.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(ctl.q_ref, [-0.3 * DT, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(sig.q_dot_ff, sig.q_dot_imu)


def test_camera_rate_is_zero_with_the_feedforward_away_from_the_singularity():
    q0 = np.radians([10.0, -5.0, 8.0])
    ctl = Controller(config(), q0)
    w_B = np.array([0.05, -0.08, 0.2])
    sig = ctl.step(10.0, DT, FEEDBACK_ONLY, (10.0, w_B), None, q0)
    kin = GimbalKinematics('yaw_roll_pitch')
    np.testing.assert_allclose(kin.camera_rate_base(q0, sig.q_dot_cmd, R_GB @ w_B), 0.0, atol=1e-9)


def test_prediction_assisted_uses_the_predicted_rate_at_t_plus_Ta_per_joint():
    ctl = Controller(config(rate_limit=np.radians(90)), np.zeros(3))
    la = ramp_prediction(9.95, [0.0, 0.0, 2.0])                   # yaw rate rising 2 rad/s²
    sig = ctl.step(10.0, DT, PREDICTION_ASSISTED, (9.995, np.array([0.0, 0.0, 0.09])), la, np.zeros(3))
    assert sig.prediction_used
    # yaw: T_a = 50 ms -> omega_z(10.05) = 2 * 0.10 = 0.2 rad/s, K = 0 ignores the live value
    assert sig.q_dot_ff[0] == pytest.approx(-0.2)
    np.testing.assert_allclose(sig.omega_ff[0], R_GB @ [0.0, 0.0, 0.2], atol=1e-12)
    np.testing.assert_allclose(sig.omega_ff[1], R_GB @ [0.0, 0.0, 0.18], atol=1e-12)   # pitch: T_a = 40 ms
    np.testing.assert_allclose(sig.omega_pred_now, R_GB @ [0.0, 0.0, 0.09], atol=1e-12)
    assert sig.q_dot_imu[0] == pytest.approx(-0.09)


def test_innovation_gain_one_anchors_the_prediction_on_the_live_gyro():
    ctl = Controller(config(innovation_gain=[1.0, 1.0, 1.0]), np.zeros(3))
    la = ramp_prediction(9.95, [0.0, 0.0, 2.0])
    live = np.array([0.0, 0.0, 0.15])                             # 0.06 above the prediction at t_s
    sig = ctl.step(10.0, DT, PREDICTION_ASSISTED, (9.995, live), la, np.zeros(3))
    assert sig.q_dot_ff[0] == pytest.approx(-(0.2 + 0.06))


def test_falls_back_to_the_live_rate_when_the_horizon_does_not_cover_t_plus_Ta():
    ctl = Controller(config(), np.zeros(3))
    la = constant_prediction(9.80, [0.0, 0.0, 1.0])               # ends at 10.00 < 10.0 + T_a
    w_B = np.array([0.0, 0.0, 0.3])
    sig = ctl.step(10.0, DT, PREDICTION_ASSISTED, (9.995, w_B), la, np.zeros(3))
    assert not sig.prediction_used
    assert sig.prediction_age == pytest.approx(0.2)
    np.testing.assert_allclose(sig.q_dot_ff, sig.q_dot_imu)
    assert sig.q_dot_ff[0] == pytest.approx(-0.3)


def test_feedback_only_ignores_an_available_prediction():
    ctl = Controller(config(), np.zeros(3))
    la = constant_prediction(9.99, [0.0, 0.0, 1.0])
    sig = ctl.step(10.0, DT, FEEDBACK_ONLY, (9.995, np.array([0.0, 0.0, 0.3])), la, np.zeros(3))
    assert not sig.prediction_used and sig.q_dot_ff[0] == pytest.approx(-0.3)


def test_stale_imu_holds_every_joint():
    ctl = Controller(config(), np.radians([5.0, 2.0, -1.0]))
    sig = ctl.step(10.0, DT, PREDICTION_ASSISTED, None, constant_prediction(9.99, [0, 0, 1.0]), np.zeros(3))
    assert not sig.imu_valid and not sig.prediction_used
    np.testing.assert_array_equal(sig.q_dot_cmd, 0.0)
    np.testing.assert_allclose(ctl.q_ref, np.radians([5.0, 2.0, -1.0]))


def test_disabled_joints_hold_and_the_rest_solve_the_reduced_problem():
    ctl = Controller(config(enabled=(True, False, False), damping=0.01), np.zeros(3))
    w_B = np.array([0.1, 0.0, 0.3])
    sig = ctl.step(10.0, DT, FEEDBACK_ONLY, (10.0, w_B), None, np.zeros(3))
    J = GimbalKinematics().jacobian(np.zeros(3))[:, [0]]
    assert sig.q_dot_cmd[0] == pytest.approx((-damped_pinv(J, 0.01) @ (R_GB @ w_B))[0])
    assert sig.q_dot_cmd[1] == 0.0 and sig.q_dot_cmd[2] == 0.0


def test_rate_angle_and_follow_limits():
    ctl = Controller(config(), np.zeros(3))
    sig = ctl.step(10.0, DT, FEEDBACK_ONLY, (10.0, np.array([0.0, 0.0, -5.0])), None, np.zeros(3))
    assert sig.q_dot_cmd[0] == pytest.approx(np.radians(60))                   # rate limit
    ctl = Controller(config(), np.radians([44.9, 0, 0]))
    ctl.step(10.0, DT, FEEDBACK_ONLY, (10.0, np.array([0.0, 0.0, -1.0])), None, np.radians([44.9, 0, 0]))
    assert ctl.q_ref[0] == pytest.approx(np.radians(45))                       # angle limit
    ctl = Controller(config(), np.radians([9.5, 0, 0]))
    ctl.step(10.0, DT, FEEDBACK_ONLY, (10.0, np.array([0.0, 0.0, -1.0])), None, np.zeros(3))
    assert ctl.q_ref[0] == pytest.approx(np.radians(10))                       # e_max around q


def test_acceleration_limit():
    ctl = Controller(config(accel_limit=np.radians(100)), np.zeros(3))
    sig = ctl.step(10.0, DT, FEEDBACK_ONLY, (10.0, np.array([0.0, 0.0, -1.0])), None, np.zeros(3))
    assert sig.q_dot_cmd[0] == pytest.approx(np.radians(100) * DT)


def test_refuses_a_start_outside_the_limits_and_bad_modes():
    with pytest.raises(ValueError):
        Controller(config(), np.radians([50.0, 0, 0]))
    ctl = Controller(config(), np.zeros(3))
    with pytest.raises(ValueError):
        ctl.step(10.0, DT, 'velocity', None, None, np.zeros(3))


def test_fast_pseudo_inverse_matches_damped_pinv():
    from gimbal_control.controller import _neg_pinv
    kin = GimbalKinematics()
    rng = np.random.default_rng(5)
    for _ in range(20):
        J = kin.jacobian(rng.uniform(-0.6, 0.6, 3))
        for cols in ([0, 1, 2], [0, 2], [1]):
            for lam in (0.01, 0.3):
                np.testing.assert_allclose(_neg_pinv(J[:, cols], lam), -damped_pinv(J[:, cols], lam), atol=1e-9)
    J = kin.jacobian(np.zeros(3))[:, [0]]                      # lam = 0 with one joint: J Jᵀ is singular
    np.testing.assert_allclose(_neg_pinv(J, 0.0), -np.linalg.pinv(J), atol=1e-9)


def test_feedback_rates_are_added_in_both_modes_only_for_enabled_joints():
    fb = np.array([0.1, -0.05, 0.2])
    for mode in (FEEDBACK_ONLY, PREDICTION_ASSISTED):
        ctl = Controller(config(enabled=(True, True, False), damping=0.01), np.zeros(3))
        sig = ctl.step(10.0, DT, mode, (10.0, np.zeros(3)), None, np.zeros(3), fb)
        np.testing.assert_allclose(sig.q_dot_fb, [0.1, -0.05, 0.0])
        np.testing.assert_allclose(sig.q_dot_cmd, [0.1, -0.05, 0.0])
    ctl = Controller(config(), np.zeros(3))
    sig = ctl.step(10.0, DT, FEEDBACK_ONLY, None, None, np.zeros(3), fb)     # IMU stale: hold
    np.testing.assert_array_equal(sig.q_dot_cmd, 0.0)
