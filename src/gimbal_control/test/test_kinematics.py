import numpy as np
import pytest

from gimbal_control.kinematics import (
    AXIS_ORDERS, PITCH, ROLL, YAW, GimbalKinematics, Limit, damped_pinv, rot_x, rot_y, rot_z)

D = np.radians


def middle_angle(order, q):
    """The angle whose cosine is the singularity measure: roll (hardware) or pitch (paper)."""
    return q[ROLL] if order == 'yaw_roll_pitch' else q[PITCH]


def random_nonsingular_q(rng, order, margin=D(20)):
    while True:
        q = rng.uniform(-np.pi / 2, np.pi / 2, 3)
        q[YAW] = rng.uniform(-np.pi, np.pi)
        if abs(np.cos(middle_angle(order, q))) > np.sin(margin):
            return q


def skew_to_vec(S):
    return np.array([S[2, 1], S[0, 2], S[1, 0]])


@pytest.mark.parametrize('order', AXIS_ORDERS)
def test_jacobian_matches_derivative_of_rotation(order):
    # ω^ = Ṙ Rᵀ: J q̇ must equal the angular velocity of R_BC(q + q̇ t), for both axis orders.
    kin = GimbalKinematics(order, R_0=rot_x(0.3) @ rot_z(-0.2))
    rng = np.random.default_rng(1)
    for _ in range(50):
        q = random_nonsingular_q(rng, order)
        q_dot = rng.normal(size=3)
        h = 1e-6
        R_dot = (kin.R_BC(q + h * q_dot) - kin.R_BC(q - h * q_dot)) / (2 * h)
        omega = skew_to_vec(R_dot @ kin.R_BC(q).T)
        np.testing.assert_allclose(kin.jacobian(q) @ q_dot, omega, atol=1e-7)


def test_paper_order_is_eq_2():
    kin = GimbalKinematics('yaw_pitch_roll')
    psi, theta, phi = 0.4, -0.7, 1.1
    s, c = np.sin, np.cos
    eq2 = np.array([[0, -s(psi), c(psi) * c(theta)],
                    [0, c(psi), s(psi) * c(theta)],
                    [1, 0, -s(theta)]])
    np.testing.assert_allclose(kin.jacobian([psi, theta, phi]), eq2, atol=1e-15)
    np.testing.assert_allclose(kin.R_BC([psi, theta, phi]), rot_z(psi) @ rot_y(theta) @ rot_x(phi))


def test_hardware_order_rotation():
    kin = GimbalKinematics('yaw_roll_pitch')
    psi, theta, phi = 0.4, -0.7, 1.1
    np.testing.assert_allclose(kin.R_BC([psi, theta, phi]), rot_z(psi) @ rot_x(phi) @ rot_y(theta))


@pytest.mark.parametrize('order', AXIS_ORDERS)
def test_singularity_measure_is_cos_of_middle_joint(order):
    kin = GimbalKinematics(order)
    rng = np.random.default_rng(2)
    for _ in range(20):
        q = rng.uniform(-np.pi, np.pi, 3)
        assert kin.singularity_measure(q) == pytest.approx(abs(np.cos(middle_angle(order, q))), abs=1e-12)


@pytest.mark.parametrize('order', AXIS_ORDERS)
def test_feedforward_cancels_base_rotation(order):
    # Acceptance: residual ᴮR_Cᵀ ω_B + J^C q̇ is 0 to 1e-9 for random non-singular q and ω_B.
    kin = GimbalKinematics(order, R_0=rot_y(0.1))
    rng = np.random.default_rng(3)
    for _ in range(200):
        q = random_nonsingular_q(rng, order)
        omega_B = rng.normal(scale=1.0, size=3)
        q_dot = kin.feedforward_rates(q, omega_B, lam=0.0)
        assert np.linalg.norm(kin.camera_rate_estimate(q, q_dot, omega_B)) < 1e-9
        assert np.linalg.norm(kin.camera_rate_base(q, q_dot, omega_B)) < 1e-9


def test_hand_check_hardware_order():
    # yaw 0, roll 30 deg, pitch 0; base rotating 20 deg/s about its y axis.
    kin = GimbalKinematics('yaw_roll_pitch')
    q = np.array([0.0, 0.0, D(30)])                   # [yaw, pitch, roll]
    q_dot = np.degrees(kin.feedforward_rates(q, [0.0, D(20), 0.0], lam=0.0))
    assert q_dot[YAW] == pytest.approx(11.547, abs=1e-3)
    assert q_dot[ROLL] == pytest.approx(0.0, abs=1e-9)
    assert q_dot[PITCH] == pytest.approx(-23.094, abs=1e-3)


@pytest.mark.parametrize('order', AXIS_ORDERS)
def test_yaw_only_base_rotation_gives_minus_omega_z(order):
    # Paper Fig. 1: for yaw-only base rotation the yaw joint turns the other way, ψ̇ = -ω_z.
    kin = GimbalKinematics(order)
    for q in ([0.0, 0.0, 0.0], [0.3, D(2), D(-3)], [-1.0, D(-5), D(4)]):
        q_dot = kin.feedforward_rates(q, [0.0, 0.0, 0.7], lam=1e-4)
        np.testing.assert_allclose(q_dot, [-0.7, 0.0, 0.0], atol=1e-6)


@pytest.mark.parametrize('order', AXIS_ORDERS)
@pytest.mark.parametrize('middle', [D(90), D(-90), D(89.99), D(-89.9)])
def test_bounded_near_singularity(order, middle):
    kin = GimbalKinematics(order)
    lam = 0.05
    q = np.array([0.2, 0.1, 0.1])
    q[ROLL if order == 'yaw_roll_pitch' else PITCH] = middle
    rng = np.random.default_rng(4)
    for _ in range(50):
        omega_B = rng.normal(size=3)
        q_dot = kin.feedforward_rates(q, omega_B, lam=lam)
        assert np.all(np.isfinite(q_dot))
        assert np.linalg.norm(q_dot) <= np.linalg.norm(omega_B) / (2 * lam) + 1e-9


def test_variable_damping_only_near_singularity():
    kin = GimbalKinematics('yaw_roll_pitch')
    far = kin.jacobian([0.0, 0.0, 0.0])
    np.testing.assert_allclose(damped_pinv(far, 0.01, lam_max=0.5, sigma_min=0.2), damped_pinv(far, 0.01))
    near = kin.jacobian([0.0, 0.0, D(89)])
    omega = np.array([0.3, 0.0, 0.0])                 # needs the lost direction
    plain = np.linalg.norm(damped_pinv(near, 0.01) @ omega)
    damped = np.linalg.norm(damped_pinv(near, 0.01, lam_max=0.5, sigma_min=0.2) @ omega)
    assert damped < plain


def test_feedback_rates_turn_camera_towards_desired():
    # A small camera-frame error e_R with K_R = k I must give camera rate k e_R (no base motion).
    kin = GimbalKinematics('yaw_roll_pitch', R_0=rot_z(0.5))
    q = np.array([0.3, -0.2, 0.4])
    e_R = np.array([0.01, -0.02, 0.015])
    q_dot = kin.feedback_rates(q, e_R, K_R=2.0 * np.eye(3), lam=0.0)
    np.testing.assert_allclose(kin.camera_rate_estimate(q, q_dot, np.zeros(3)), 2.0 * e_R, atol=1e-12)


def test_rejects_bad_arguments():
    with pytest.raises(ValueError):
        GimbalKinematics('pitch_yaw_roll')
    with pytest.raises(ValueError):
        GimbalKinematics(R_0=2 * np.eye(3))
    with pytest.raises(ValueError):
        damped_pinv(np.eye(3), -0.1)


# ---- Limit -------------------------------------------------------------------------------------

def make_limit():
    return Limit(q_min=[-D(90), -D(45), -D(30)], q_max=[D(90), D(45), D(30)],
                 q_dot_max=[1.0, 1.0, 1.0], q_ddot_max=[10.0, 10.0, 10.0])


def test_limit_passes_small_commands():
    lim = make_limit()
    np.testing.assert_allclose(lim([0, 0, 0], [0.01, -0.02, 0.0], [0, 0, 0], 0.01), [0.01, -0.02, 0.0])


def test_limit_velocity_and_acceleration():
    lim = make_limit()
    out = lim([0, 0, 0], [5.0, -5.0, 0.5], [0, 0, 0.45], 0.01)
    np.testing.assert_allclose(out, [0.1, -0.1, 0.5])          # accel 10 rad/s² x 0.01 s
    out = lim([0, 0, 0], [5.0, -5.0, 0.0], [0.95, -0.95, 0.0], 0.01)
    np.testing.assert_allclose(out, [1.0, -1.0, 0.0])          # velocity limit 1 rad/s


def test_limit_never_passes_the_joint_limit():
    lim = make_limit()
    dt = 0.01
    q = np.array([D(89.9), 0.0, 0.0])
    out = lim(q, [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], dt)
    assert q[YAW] + out[YAW] * dt <= D(90) + 1e-12
    assert out[YAW] <= np.sqrt(2 * 10.0 * (D(90) - q[YAW])) + 1e-12


def test_limit_brakes_before_the_joint_limit():
    lim = make_limit()
    dt, q, qd = 0.01, np.zeros(3), np.zeros(3)
    for _ in range(500):                              # keep pushing yaw up at full rate
        qd = lim(q, [1.0, 0.0, 0.0], qd, dt)
        q = q + qd * dt
        assert q[YAW] <= D(90) + 1e-9
    assert q[YAW] > D(89)


def test_limit_outside_range_only_allows_return():
    lim = make_limit()
    q = np.array([D(95), 0.0, -D(35)])
    out = lim(q, [0.5, 0.0, -0.5], [0.5, 0.0, -0.5], 0.01)
    assert out[YAW] == 0.0 and out[ROLL] == 0.0
    out = lim(q, [-0.5, 0.0, 0.5], [-0.5, 0.0, 0.5], 0.01)
    np.testing.assert_allclose(out, [-0.5, 0.0, 0.5])
    assert not lim.within(q) and lim.within([0, 0, 0])


def test_limit_rejects_bad_input():
    with pytest.raises(ValueError):
        Limit([0, 0, 0], [0, 1, 1], [1, 1, 1], [1, 1, 1])
    with pytest.raises(ValueError):
        Limit([-1, -1], [1, 1], [1, 1], [1, 1])
    lim = make_limit()
    with pytest.raises(ValueError):
        lim([0, 0, 0], [np.nan, 0, 0], [0, 0, 0], 0.01)
    with pytest.raises(ValueError):
        lim([0, 0, 0], [0, 0, 0], [0, 0, 0], 0.0)
