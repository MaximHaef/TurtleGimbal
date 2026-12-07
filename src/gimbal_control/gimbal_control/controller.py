"""Control law of the gimbal_control node, pure numpy (eqs. 9-11, Paper_changes.md §9, §11).

One tick at time t with period dt. ω_gyr is the newest IMU A gyro sample (stamp t_s), rotated into
the robot frame B; the kinematics work in the gimbal base frame G (ω_G = ᴳR_B ω_B).

    feedback_only:        ω_ff = ω_gyr(t_s)                          measured base rate (as imu_stab)
    prediction_assisted:  ω_ff,i = ω̂(t + T_a,i) + K ⊙ (ω_gyr(t_s) − ω̂(t_s))
                          ω̂ = weighted mean of the newest prediction (eqs. 8, 9). K = 0 is the
                          paper's eq. (9); K = 1 anchors the prediction on the live gyro.
                          Falls back to feedback_only when the prediction does not cover t + T_a,i.
    q̇_ff,i = −[J#_λ ᴳR_B ω_ff,i]_i     J: columns of J^G_ω(q_ref) for the enabled joints
    q̇_fb                                image feedback on yaw and pitch (vision_feedback.py, §12), given
    q̇_cmd = q̇_ff + q̇_fb, clipped to the rate limit (and the acceleration limit, if set)
    q_ref ← clip(q_ref + dt·q̇_cmd, ±q_limit), kept within e_max of the measured q   (eq. 11)

Each enabled joint i uses its own actuation delay T_a,i (setpoint to joint motion). Disabled
joints hold their setpoint. Without an IMU sample (stale) q̇_cmd = 0: all joints hold.
Angles in rad, rates in rad/s, the joint order is always yaw, pitch, roll (kinematics.py).
"""
from dataclasses import dataclass, field

import numpy as np

from gimbal_control.kinematics import GimbalKinematics

FEEDBACK_ONLY, PREDICTION_ASSISTED = 'feedback_only', 'prediction_assisted'
MODES = (FEEDBACK_ONLY, PREDICTION_ASSISTED)
NAN3 = (np.nan, np.nan, np.nan)


def _clip(x, lo, hi):
    return np.minimum(np.maximum(x, lo), hi)      # np.clip has a large per-call overhead


def _inv3(A):
    """Inverse of a 3x3 matrix by cofactors (np.linalg costs ~50 µs per call); None if singular."""
    (a, b, c), (d, e, f), (g, h, i) = A.tolist()
    co = [[e * i - f * h, c * h - b * i, b * f - c * e],
          [f * g - d * i, a * i - c * g, c * d - a * f],
          [d * h - e * g, b * g - a * h, a * e - b * d]]
    det = a * co[0][0] + b * co[1][0] + c * co[2][0]
    if abs(det) < 1e-12:
        return None
    return np.array(co) / det


def _neg_pinv(J, lam):
    """-J#_λ = -Jᵀ (J Jᵀ + λ² I)⁻¹, as kinematics.damped_pinv but cheaper (called every tick)."""
    A = J @ J.T + (lam * lam) * np.eye(3)
    inv = _inv3(A)
    return -(J.T @ (inv if inv is not None else np.linalg.pinv(A)))


def _vec3(name, value):
    v = np.broadcast_to(np.asarray(value, dtype=float), (3,)).copy()
    if not np.all(np.isfinite(v)):
        raise ValueError(f'{name} must be finite')
    return v


@dataclass
class ControlConfig:
    R_GB: np.ndarray                    # ᴳR_B, robot base frame B -> gimbal base frame G
    q_limit: np.ndarray                 # rad, |q_ref| <= q_limit per joint (around the saved zero)
    rate_limit: np.ndarray              # rad/s per joint
    follow_limit: float                 # rad, e_max: |q_ref - q| <= e_max (anti-windup, eq. 11)
    actuation_delay: np.ndarray         # s, T_a per joint
    enabled: tuple = (True, True, True)
    accel_limit: np.ndarray = field(default_factory=lambda: np.zeros(3))   # rad/s², 0 = off
    innovation_gain: np.ndarray = field(default_factory=lambda: np.zeros(3))  # K per B axis
    damping: float = 0.01               # λ of J#_λ
    axis_order: str = 'yaw_roll_pitch'

    def __post_init__(self):
        self.R_GB = np.asarray(self.R_GB, dtype=float)
        if self.R_GB.shape != (3, 3) or not np.allclose(self.R_GB @ self.R_GB.T, np.eye(3), atol=1e-6):
            raise ValueError('R_GB must be a rotation matrix')
        for name in ('q_limit', 'rate_limit', 'actuation_delay', 'accel_limit', 'innovation_gain'):
            setattr(self, name, _vec3(name, getattr(self, name)))
        if np.any(self.q_limit <= 0) or np.any(self.rate_limit <= 0):
            raise ValueError('q_limit and rate_limit must be > 0')
        if np.any(self.accel_limit < 0) or np.any(self.actuation_delay < 0):
            raise ValueError('accel_limit and actuation_delay must be >= 0')
        if self.follow_limit <= 0 or self.damping < 0:
            raise ValueError('follow_limit must be > 0 and damping >= 0')
        self.enabled = tuple(bool(e) for e in self.enabled)
        if len(self.enabled) != 3 or not any(self.enabled):
            raise ValueError('enabled needs 3 flags (yaw, pitch, roll), at least one true')


@dataclass
class Signals:
    """Everything one tick computed, for logging (F8). G = gimbal base frame."""
    imu_valid: bool = False
    prediction_used: bool = False
    imu_age: float = np.nan             # s, t - t_s
    prediction_age: float = np.nan      # s, t - t_k of the prediction in use (or offered)
    ess: float = np.nan                 # effective sample size of the eq. (8) weights
    omega_imu: np.ndarray = field(default_factory=lambda: np.array(NAN3))       # ω_gyr in G
    omega_pred_now: np.ndarray = field(default_factory=lambda: np.array(NAN3))  # ω̂(t_s) in G
    omega_ff: np.ndarray = field(default_factory=lambda: np.full((3, 3), np.nan))  # row i: ω_ff,i in G
    q: np.ndarray = field(default_factory=lambda: np.array(NAN3))               # measured
    q_ref: np.ndarray = field(default_factory=lambda: np.array(NAN3))
    q_dot_imu: np.ndarray = field(default_factory=lambda: np.zeros(3))  # what feedback_only would send
    q_dot_ff: np.ndarray = field(default_factory=lambda: np.zeros(3))
    q_dot_fb: np.ndarray = field(default_factory=lambda: np.zeros(3))
    q_dot_cmd: np.ndarray = field(default_factory=lambda: np.zeros(3))  # applied: (q_ref_new - q_ref) / dt


class Controller:

    def __init__(self, cfg, q_ref0):
        self.cfg = cfg
        self.kin = GimbalKinematics(cfg.axis_order)
        self.idx = [i for i in range(3) if cfg.enabled[i]]
        self.q_ref = _vec3('q_ref0', q_ref0)
        for i in self.idx:
            if abs(self.q_ref[i]) > cfg.q_limit[i]:
                raise ValueError(f'joint {i} starts at {np.degrees(self.q_ref[i]):.1f} deg, '
                                 f'outside ±{np.degrees(cfg.q_limit[i]):.0f} deg')
        self.q_dot_prev = np.zeros(3)

    def step(self, t, dt, mode, imu, lookahead, q_meas, q_dot_fb=None):
        """One tick. imu: (t_s, omega_B) or None (stale); lookahead: Lookahead or None;
        q_meas: measured joint angles (3,); q_dot_fb: feedback rates (3,) or None (zero), used for
        the enabled joints in both modes. Returns Signals; self.q_ref is the new setpoint."""
        if dt <= 0:
            raise ValueError('dt must be > 0')
        if mode not in MODES:
            raise ValueError(f'mode must be one of {MODES}, got {mode!r}')
        cfg, idx = self.cfg, self.idx
        q_meas = np.asarray(q_meas, dtype=float)
        sig = Signals(q=q_meas.copy())
        if lookahead is not None:
            sig.prediction_age = t - lookahead.t_k
            sig.ess = lookahead.effective_sample_size()

        q_dot_ff = np.zeros(3)
        if imu is not None:
            t_s, w_B = imu[0], np.asarray(imu[1], dtype=float)
            sig.imu_valid, sig.imu_age = True, t - t_s
            sig.omega_imu = cfg.R_GB @ w_B
            P = _neg_pinv(self.kin.jacobian(self.q_ref)[:, idx], cfg.damping)   # (n, 3)
            sig.q_dot_imu[idx] = P @ sig.omega_imu
            q_dot_ff = sig.q_dot_imu.copy()
            for i in idx:
                sig.omega_ff[i] = sig.omega_imu
            if mode == PREDICTION_ASSISTED and lookahead is not None:
                now_B = lookahead.mean_at(t_s)
                ahead_B = [lookahead.mean_at(t + cfg.actuation_delay[i]) for i in idx]
                if now_B is not None and all(a is not None for a in ahead_B):
                    sig.prediction_used = True
                    sig.omega_pred_now = cfg.R_GB @ now_B
                    for k, i in enumerate(idx):
                        w_G = cfg.R_GB @ (ahead_B[k] + cfg.innovation_gain * (w_B - now_B))
                        sig.omega_ff[i] = w_G
                        q_dot_ff[i] = (P @ w_G)[k]
        sig.q_dot_ff = q_dot_ff
        if q_dot_fb is not None:
            sig.q_dot_fb[idx] = np.asarray(q_dot_fb, dtype=float)[idx]

        cmd = np.zeros(3)
        if sig.imu_valid:
            cmd[idx] = q_dot_ff[idx] + sig.q_dot_fb[idx]
        cmd = _clip(cmd, -cfg.rate_limit, cfg.rate_limit)
        a = cfg.accel_limit
        limited = a > 0
        if limited.any():
            cmd[limited] = _clip(cmd[limited], self.q_dot_prev[limited] - a[limited] * dt,
                                 self.q_dot_prev[limited] + a[limited] * dt)
        new = self.q_ref.copy()
        new[idx] = self.q_ref[idx] + dt * cmd[idx]
        if np.all(np.isfinite(q_meas[idx])):     # anti-windup first, so the angle limit always wins
            new[idx] = _clip(new[idx], q_meas[idx] - cfg.follow_limit, q_meas[idx] + cfg.follow_limit)
        new[idx] = _clip(new[idx], -cfg.q_limit[idx], cfg.q_limit[idx])
        sig.q_dot_cmd = (new - self.q_ref) / dt
        self.q_dot_prev = sig.q_dot_cmd.copy()
        self.q_ref = new
        sig.q_ref = new.copy()
        return sig
