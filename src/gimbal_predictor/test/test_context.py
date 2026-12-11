"""covered_command: which command is t_k when IMU A arrives later than the commands (no ROS)."""
import numpy as np
import pytest

from gimbal_predictor.context import ContextError, ContextSpec, build_context, covered_command
from gimbal_predictor.history import History

IMU_PERIOD = 0.01
MAX_LAG = 0.1
SPEC = ContextSpec(history=30, cmd_history=15, state_timeout=0.1, max_imu_gap=0.03, max_cmd_gap=0.05)


def streams(t_end, imu_delay):
    """Commands every 20 ms up to t_end (u = (stamp, -stamp), to tell them apart), odometry every 20 ms,
    IMU A every 10 ms but only the samples that have arrived by t_end (stamp <= t_end - imu_delay)."""
    commands, odom, imu = History(65), History(100), History(130)
    for t in np.arange(0.0, t_end + 1e-9, 0.02):
        commands.add(t, (t, -t))
        odom.add(t, 0.1)
    for t in np.arange(0.0, t_end - imu_delay + 1e-9, IMU_PERIOD):
        imu.add(t, (0.0, 0.0, 0.5))
    return commands, odom, imu


def test_imu_ahead_gives_newest_command():
    """Predictor on the gimbal Pi: IMU A is current, so t_k is the newest command, as before."""
    commands, odom, imu = streams(2.0, imu_delay=0.0)
    t_k, u = covered_command(commands, imu, IMU_PERIOD, MAX_LAG)
    assert t_k == pytest.approx(2.0)
    assert u == pytest.approx([2.0, -2.0])


def test_late_imu_gives_older_command_with_valid_context():
    """Predictor on the robot Pi: IMU A 45 ms late. The newest command would fail build_context
    (newest IMU A sample more than 30 ms before t_k); the covered one passes."""
    commands, odom, imu = streams(2.0, imu_delay=0.045)
    with pytest.raises(ContextError, match='newest IMU A sample'):
        build_context(2.0, commands, odom, imu, SPEC)
    t_k, u = covered_command(commands, imu, IMU_PERIOD, MAX_LAG)
    newest_imu = imu.at_or_before(np.inf)[0]
    assert t_k <= newest_imu + IMU_PERIOD
    assert t_k == pytest.approx(1.96)       # the newest command stamp the IMU covers
    assert u == pytest.approx([t_k, -t_k])
    context, v0, w0 = build_context(t_k, commands, odom, imu, SPEC)
    assert context.shape == (SPEC.context_dim,)
    assert v0 == pytest.approx(0.1) and w0 == pytest.approx(0.5)


def test_stopped_imu_is_rejected():
    """IMU A stopped 0.5 s ago: no silently old prediction."""
    commands, odom, imu = streams(2.0, imu_delay=0.5)
    with pytest.raises(ContextError, match='lags the newest command'):
        covered_command(commands, imu, IMU_PERIOD, MAX_LAG)


def test_no_samples_yet():
    with pytest.raises(ContextError):
        covered_command(History(10), History(10), IMU_PERIOD, MAX_LAG)
