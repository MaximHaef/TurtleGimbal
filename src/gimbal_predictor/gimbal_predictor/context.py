"""Network context C_k at the command stamp t_k, without ROS (Paper_changes.md 7).

Must give the same vector as tools/flow_predictor/dataset.py (make_windows +
layers.pack_context) for the same samples; tools/flow_predictor/test_export.py
checks this. Layout, d_c = 2L + 1 + 3H:

    [v_cmd, w_cmd] of the last L /base_command messages, oldest first   (2L)
    v from /odom, newest sample at or before t_k                         (1)
    IMU A gyro in B of the last H samples, oldest first                  (3H)

All samples have stamp <= t_k. Like make_windows, the context is rejected if
two neighbouring commands are more than max_cmd_gap apart, two neighbouring
IMU A samples (or the newest one and t_k) more than max_imu_gap apart, or the
odometry sample is older than state_timeout. The IMU history is taken by
sample index, as in training, so IMU A must report at the training rate.

IMU A is stamped by the gimbal Pi and t_k by the robot Pi. The training data
compares them directly, so this does too: the Pis must be chrony-synced (T5).
"""
import math
from dataclasses import dataclass

import numpy as np


class ContextError(Exception):
    """No valid context at this t_k; the message says why."""


@dataclass
class ContextSpec:
    history: int            # H, IMU A samples
    cmd_history: int        # L, /base_command messages
    state_timeout: float    # s
    max_imu_gap: float      # s
    max_cmd_gap: float      # s

    @property
    def context_dim(self):
        return 2 * self.cmd_history + 1 + 3 * self.history

    @classmethod
    def from_window(cls, window):
        """From the `window` entry of a model.yaml (dataset.WindowConfig as dict)."""
        return cls(**{k: window[k] for k in
                      ('history', 'cmd_history', 'state_timeout', 'max_imu_gap', 'max_cmd_gap')})


def covered_command(commands, imu, imu_period, max_lag):
    """t_k and u_k = (v_cmd, w_cmd) of the newest command that IMU A already covers.

    In training, t_k is a command stamp and the newest IMU A sample at or before it
    is at most about one IMU period older. Live, IMU A can arrive later than the
    commands (predictor on the robot Pi: the commands are local, IMU A crosses the
    cable). Taking the newest command with stamp <= newest IMU A stamp + imu_period
    keeps that relation instead of rejecting the context; on the gimbal Pi, where
    IMU A is ahead of the commands, this is simply the newest command.

    raises ContextError if there is no such command, or if it is more than max_lag
    older than the newest command (IMU A stopped, or the Pi clocks are not synced).
    """
    newest_imu = imu.at_or_before(math.inf)
    newest_cmd = commands.at_or_before(math.inf)
    if newest_imu is None or newest_cmd is None:
        raise ContextError('no IMU A sample or no command yet')
    cmd = commands.at_or_before(newest_imu[0] + imu_period)
    if cmd is None:
        raise ContextError('no command at or before the newest IMU A sample')
    if newest_cmd[0] - cmd[0] > max_lag:
        raise ContextError(f'IMU A lags the newest command by {newest_cmd[0] - cmd[0]:.3f} s > {max_lag} s '
                           '(IMU stopped, or the Pi clocks are not synced)')
    return cmd[0], np.asarray(cmd[1], dtype=float)


def build_context(t_k, commands, odom_v, imu, spec):
    """Context at t_k.

    commands: History of (v_cmd, w_cmd), robot Pi stamps
    odom_v:   History of v [m/s], robot Pi stamps
    imu:      History of IMU A gyro (3,) in B [rad/s], gimbal Pi stamps
    returns   (context (d_c,), v0, w0): v0 from /odom and w0 = newest IMU A yaw rate,
              the start state of the rollout as in training
    raises    ContextError
    """
    cmd = commands.last_n_at_or_before(t_k, spec.cmd_history)
    if cmd is None:
        raise ContextError(f'fewer than {spec.cmd_history} commands before t_k')
    cmd_t, u = cmd
    if np.any(np.diff(cmd_t) > spec.max_cmd_gap):
        raise ContextError(f'command gap > {spec.max_cmd_gap} s in the last {spec.cmd_history} commands')

    odom = odom_v.at_or_before(t_k)
    if odom is None or t_k - odom[0] > spec.state_timeout:
        raise ContextError(f'no /odom sample within {spec.state_timeout} s before t_k')
    v0 = float(odom[1])

    hist = imu.last_n_at_or_before(t_k, spec.history)
    if hist is None:
        raise ContextError(f'fewer than {spec.history} IMU A samples before t_k')
    imu_t, gyro = hist
    if t_k - imu_t[-1] > spec.max_imu_gap:
        raise ContextError(f'newest IMU A sample more than {spec.max_imu_gap} s before t_k '
                           '(IMU stopped, or the Pi clocks are not synced)')
    if np.any(np.diff(imu_t) > spec.max_imu_gap):
        raise ContextError(f'IMU A gap > {spec.max_imu_gap} s in the last {spec.history} samples')

    context = np.concatenate([u.ravel(), [v0], gyro.ravel()])
    return context, v0, float(gyro[-1, 2])
