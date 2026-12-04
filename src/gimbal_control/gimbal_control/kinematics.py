"""Three-axis gimbal kinematics (paper Sec. II-A, eqs. 1, 2) and joint-rate commands (eq. 10).

Symbols follow Bravo_Team.md:

- q = [psi, theta, phi] = [yaw, pitch, roll] joint angles in rad, **always in this order**,
  whatever the order of the joints along the chain.
- ᴮR_C = R_BC(q): maps camera-frame vectors to the base frame, including R_0 (eq. 1 without ᵂR_B).
- ᴮω_C/W = ᴮω_B/W + J^B_ω(q) q̇ (eq. 2): J^B_ω maps joint rates to angular velocity in the
  base frame. Its columns follow q (yaw, pitch, roll).
- J#_λ = Jᵀ (J Jᵀ + λ² I)⁻¹ (damped pseudo-inverse, Sec. II-C).
- q̇_ff = -J#_λ ᴮω̂_B/W,  q̇_fb = J#_λ ᴮR_C K_R e_R,  q̇_cmd = Limit(q̇_ff + q̇_fb) (eq. 10).

Axis order (`axis_order`):

- ``'yaw_roll_pitch'`` (default, verified on the hardware on 2026-12-03): outer yaw about base z,
  middle roll about the local x axis, inner pitch about the local y axis:
  ᴮR_C = Rz(psi) Rx(phi) Ry(theta) R_0. Singular when cos(phi) = 0 (roll = ±90°).
- ``'yaw_pitch_roll'`` (the paper's assumption, eq. 1): ᴮR_C = Rz(psi) Ry(theta) Rx(phi) R_0.
  Singular when cos(theta) = 0. J^B_ω is then exactly eq. (2).

The camera-frame form ᶜω_C/W = ᴮR_Cᵀ ᴮω_B/W + J^C q̇ with J^C = ᴮR_Cᵀ J^B_ω gives the same
damped pseudo-inverse rates (J#_λ is invariant under a rotation of the output frame).

Units: rad, rad/s, rad/s². Joint offsets and motor directions are not handled here; the motor
driver converts between motor degrees and these joint angles.
"""
import numpy as np

AXIS_ORDERS = ('yaw_roll_pitch', 'yaw_pitch_roll')
YAW, PITCH, ROLL = 0, 1, 2          # indices into q, q̇ and the columns of J


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def damped_pinv(J, lam, lam_max=0.0, sigma_min=0.0):
    """J#_λ = Jᵀ (J Jᵀ + λ² I)⁻¹.

    lam: damping λ >= 0 (λ = 0 gives the exact inverse, only for tests away from singularities).
    Optional singularity-dependent damping: if the smallest singular value σ of J is below
    `sigma_min`, λ² grows to lam² + (1 - (σ/sigma_min)²) lam_max². With the defaults (0) the
    damping is the constant λ of the paper. For any λ > 0 the gain |J#_λ| is at most 1/(2λ).
    """
    if lam < 0 or lam_max < 0 or sigma_min < 0:
        raise ValueError('lam, lam_max and sigma_min must be >= 0')
    J = np.asarray(J, dtype=float)
    lam2 = lam * lam
    if sigma_min > 0.0 and lam_max > 0.0:
        sigma = np.linalg.svd(J, compute_uv=False)[-1]
        if sigma < sigma_min:
            lam2 += (1.0 - (sigma / sigma_min) ** 2) * lam_max * lam_max
    return J.T @ np.linalg.inv(J @ J.T + lam2 * np.eye(J.shape[0]))


class GimbalKinematics:
    """Kinematics of one gimbal: axis order and camera mounting R_0."""

    def __init__(self, axis_order='yaw_roll_pitch', R_0=None):
        if axis_order not in AXIS_ORDERS:
            raise ValueError(f'axis_order must be one of {AXIS_ORDERS}, got {axis_order!r}')
        self.axis_order = axis_order
        self.R_0 = np.eye(3) if R_0 is None else np.asarray(R_0, dtype=float)
        if self.R_0.shape != (3, 3) or not np.allclose(self.R_0.T @ self.R_0, np.eye(3), atol=1e-9):
            raise ValueError('R_0 must be a 3x3 rotation matrix')

    def R_BC(self, q):
        """ᴮR_C(q), eq. (1) without ᵂR_B."""
        psi, theta, phi = q
        if self.axis_order == 'yaw_roll_pitch':
            return rot_z(psi) @ rot_x(phi) @ rot_y(theta) @ self.R_0
        return rot_z(psi) @ rot_y(theta) @ rot_x(phi) @ self.R_0

    def jacobian(self, q):
        """J^B_ω(q): columns = joint axes in the base frame, ordered yaw, pitch, roll (as q)."""
        psi, theta, phi = q
        cps, sps = np.cos(psi), np.sin(psi)
        J = np.zeros((3, 3))
        J[:, YAW] = (0.0, 0.0, 1.0)
        if self.axis_order == 'yaw_roll_pitch':
            cph, sph = np.cos(phi), np.sin(phi)
            J[:, ROLL] = (cps, sps, 0.0)                       # Rz(psi) e_x
            J[:, PITCH] = (-sps * cph, cps * cph, sph)          # Rz(psi) Rx(phi) e_y
        else:
            cth, sth = np.cos(theta), np.sin(theta)
            J[:, PITCH] = (-sps, cps, 0.0)                      # Rz(psi) e_y
            J[:, ROLL] = (cps * cth, sps * cth, -sth)           # Rz(psi) Ry(theta) e_x, eq. (2)
        return J

    def singularity_measure(self, q):
        """|det J^B_ω| = |cos| of the middle joint angle: 1 far from, 0 at the singularity."""
        return abs(np.linalg.det(self.jacobian(q)))

    def camera_rate_base(self, q, q_dot, omega_B):
        """ᴮω_C/W = ᴮω_B/W + J^B_ω q̇ (eq. 2), in the base frame."""
        return np.asarray(omega_B, dtype=float) + self.jacobian(q) @ np.asarray(q_dot, dtype=float)

    def camera_rate_estimate(self, q, q_dot_measured, omega_B):
        """"Virtual IMU B": camera angular velocity in the camera frame, ᶜω_C/W = ᴮR_Cᵀ ᴮω_C/W.

        Built from IMU A (omega_B, in the base frame after its calibration) and the encoders
        (q, q_dot_measured). It is only as good as this model (axis order, R_0, joint offsets) and
        the encoder rates; it is NOT an independent measurement of the camera motion. Use an
        independent check (e.g. AprilTag image jitter) to evaluate stabilization with it.
        """
        return self.R_BC(q).T @ self.camera_rate_base(q, q_dot_measured, omega_B)

    def feedforward_rates(self, q, omega_B_hat, lam, **damping):
        """q̇_ff = -J#_λ ᴮω̂_B/W (eq. 10); omega_B_hat is the predicted base rate at t + T_a."""
        return -damped_pinv(self.jacobian(q), lam, **damping) @ np.asarray(omega_B_hat, dtype=float)

    def feedback_rates(self, q, e_R, K_R, lam, **damping):
        """q̇_fb = J#_λ ᴮR_C K_R e_R (eq. 10); e_R in the current camera frame, K_R 3x3 in 1/s."""
        K_R = np.asarray(K_R, dtype=float)
        return damped_pinv(self.jacobian(q), lam, **damping) @ self.R_BC(q) @ K_R @ np.asarray(e_R, dtype=float)


class Limit:
    """Limit of eq. (10): joint-angle, velocity and acceleration constraints, per joint (q order).

    All limits are required (ARCHITECTURE.md has no values yet). For each joint the command is
    first clipped to the acceleration window around the previous command, then to the velocity
    limit and to the angle limits. The angle limit has priority over the acceleration limit:
    the joint is never commanded past q_max/q_min within one period, and near a limit the rate is
    also bounded by sqrt(2 a d) (d = distance to the limit) so it can brake in time. Outside the
    range only motion back towards it is allowed (it is not forced back).
    """

    def __init__(self, q_min, q_max, q_dot_max, q_ddot_max):
        self.q_min = np.asarray(q_min, dtype=float)
        self.q_max = np.asarray(q_max, dtype=float)
        self.q_dot_max = np.asarray(q_dot_max, dtype=float)
        self.q_ddot_max = np.asarray(q_ddot_max, dtype=float)
        for name in ('q_min', 'q_max', 'q_dot_max', 'q_ddot_max'):
            if getattr(self, name).shape != (3,):
                raise ValueError(f'{name} must have 3 values (yaw, pitch, roll)')
        if np.any(self.q_min >= self.q_max):
            raise ValueError('q_min must be below q_max')
        if np.any(self.q_dot_max <= 0) or np.any(self.q_ddot_max <= 0):
            raise ValueError('q_dot_max and q_ddot_max must be > 0')

    def __call__(self, q, q_dot_cmd, q_dot_prev, dt):
        if dt <= 0:
            raise ValueError('dt must be > 0')
        q = np.asarray(q, dtype=float)
        cmd = np.asarray(q_dot_cmd, dtype=float)
        prev = np.asarray(q_dot_prev, dtype=float)
        if not (np.all(np.isfinite(q)) and np.all(np.isfinite(cmd)) and np.all(np.isfinite(prev))):
            raise ValueError('non-finite input to Limit')
        step = self.q_ddot_max * dt
        out = np.clip(cmd, prev - step, prev + step)
        up_dist = np.maximum(self.q_max - q, 0.0)
        down_dist = np.maximum(q - self.q_min, 0.0)
        upper = np.minimum.reduce([self.q_dot_max, up_dist / dt, np.sqrt(2.0 * self.q_ddot_max * up_dist)])
        lower = -np.minimum.reduce([self.q_dot_max, down_dist / dt, np.sqrt(2.0 * self.q_ddot_max * down_dist)])
        return np.clip(out, lower, upper)

    def within(self, q):
        q = np.asarray(q, dtype=float)
        return bool(np.all(q >= self.q_min) and np.all(q <= self.q_max))
