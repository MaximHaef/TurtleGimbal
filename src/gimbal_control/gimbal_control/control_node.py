"""gimbal_control node (ARCHITECTURE.md 4.3; Paper_changes.md §9-§11).

Control law: controller.py. In short, every control_period:
- feedback_only: the joints cancel the live IMU A base rate (what tools/gimbal_can/imu_stab.py does);
- prediction_assisted: they cancel the predicted base rate at t + T_a (eqs. 8, 9) instead, and fall
  back to the live rate while no prediction covers t + T_a.
The joint-rate command is integrated into position setpoints for the JC2804 motors (eq. 11).
Both modes add the image feedback q̇_fb on yaw and pitch from the AprilTag offset (vision_feedback.py,
Paper_changes.md §12) when `vision_gain` > 0 and the tracking calibration is loaded.

Inputs:  /gimbal/imu_a       sensor_msgs/Imu from imu_node: calibrated IMU A gyro, sensor frame A,
                             gimbal Pi stamps. Rotated into B with ᴮR_A (`mounting_file`, or the
                             R_BA of the predictor's `model`: both nodes must use the same).
         /gimbal/prediction  BaseMotionCandidates (predictor), stamp t_k on the robot Pi clock.
         /gimbal/tag         TagObservation (vision node), stamp = exposure time (gimbal Pi clock).
Output:  setpoints over CAN, and /gimbal/control_state (GimbalControlState) every tick.

Threads: the subscriptions run in the executor; the loop runs in its own thread at a fixed period
(time.monotonic), optionally pinned to one CPU core (`cpu_core`). One lock guards the shared
inputs; a tick holds it for the computation only, not for the CAN exchange.

Start: waits for IMU A, enables the motors where they are (home them first:
tools/gimbal_can/gimbal_home.py) and refuses to run if an enabled joint is outside its limit.
Failure (no CAN reply, follow error above `follow_abort`): the loop stops and the motors keep
holding their last setpoint (the drivers have no timeout or disable; emergency stop = cut the
12 V). IMU A older than `imu_timeout`: all joints hold until it is back.

`dry_run`: no CAN, the measured angles are the setpoints (testing without motors).
Mode switch at runtime: ros2 param set /gimbal_control mode prediction_assisted
"""
import json
import math
import os
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import rclpy
import yaml
from gimbal_interfaces.msg import BaseMotionCandidates, GimbalControlState, TagObservation
from geometry_msgs.msg import Vector3
from rcl_interfaces.msg import SetParametersResult
from rclpy.exceptions import ParameterUninitializedException
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.time import Time
from sensor_msgs.msg import Imu

from gimbal_control.controller import MODES, PREDICTION_ASSISTED, ControlConfig, Controller
from gimbal_control.kinematics import PITCH, YAW, rot_z
from gimbal_control.lookahead import Lookahead
from gimbal_control.vision_feedback import VisionFeedback

JOINTS = ('yaw', 'pitch', 'roll')
IMU_WAIT = 5.0          # s, warn while waiting for the first IMU A sample at start
IMU_BUFFER = 200        # samples kept to weight a prediction that arrives late (2 s at 100 Hz)
REPORT_EVERY = 5.0      # s
FUTURE_TOLERANCE = 0.01  # s, a prediction stamped further ahead of the local clock is a clock problem
GIL_SWITCH = 0.0005     # s; Python's default 5 ms would let the executor thread delay a tick


def to_sec(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def rotation(R, what):
    R = np.asarray(R, dtype=float)
    if R.shape != (3, 3) or not np.allclose(R @ R.T, np.eye(3), atol=1e-3) or np.linalg.det(R) < 0:
        raise ValueError(f'{what}: R_BA is not a rotation matrix')
    return R


def load_R_BA(mounting_file, model, models_dir):
    """ᴮR_A and where it came from: `mounting_file` (imu_mounting.py YAML) if set, else the
    model.yaml of `model` (a folder name in models_dir or a path), as the predictor does."""
    if mounting_file:
        with open(mounting_file) as f:
            return rotation(yaml.safe_load(f)['R_BA'], mounting_file), mounting_file
    if not model or model.lower() == 'none':
        raise ValueError('IMU A mounting unknown: set mounting_file (or model)')
    folder = Path(model).expanduser() if '/' in model else Path(models_dir) / model
    path = folder / 'model.yaml'
    with open(path) as f:
        return rotation(yaml.safe_load(f)['R_BA'], str(path)), str(path)


def vec3(v):
    return Vector3(x=float(v[0]), y=float(v[1]), z=float(v[2]))


class ControlNode(Node):

    def __init__(self):
        super().__init__('gimbal_control')
        # TBD values (ARCHITECTURE.md 5.3) have no default: set them in gimbal_bringup/config/gimbal.yaml.
        self.declare_parameter('control_period', Parameter.Type.DOUBLE)            # s
        self.declare_parameter('actuation_delay', Parameter.Type.DOUBLE_ARRAY)     # s, T_a [yaw, pitch, roll]
        self.declare_parameter('mode', 'feedback_only')                            # runtime switch (F7)
        self.declare_parameter('dry_run', False)
        self.declare_parameter('can_channel', 'can0')
        self.declare_parameter('axes', list(JOINTS))                               # joints that move
        self.declare_parameter('model', 'none')                                    # as the predictor's
        self.declare_parameter('mounting_file', '')                                # as the predictor's
        self.declare_parameter('gimbal_yaw_in_base', -90.0)                        # deg, ᴮR_G = Rz(this)
        self.declare_parameter('axis_order', 'yaw_roll_pitch')
        self.declare_parameter('motor_ids', [1, 3, 2])                             # yaw, pitch, roll
        self.declare_parameter('joint_signs', [1.0, -1.0, 1.0])
        self.declare_parameter('damping', 0.01)                                    # λ
        self.declare_parameter('joint_limits', [45.0, 30.0, 20.0])                 # deg, ±
        self.declare_parameter('rate_limit', 60.0)                                 # deg/s
        self.declare_parameter('accel_limit', 0.0)                                 # deg/s², 0 = off
        self.declare_parameter('follow_limit', 10.0)                               # deg, e_max (eq. 11)
        self.declare_parameter('follow_abort', 15.0)                               # deg
        self.declare_parameter('imu_timeout', 0.2)                                 # s
        self.declare_parameter('innovation_gain', [0.0, 0.0, 0.0])                 # K per B axis
        self.declare_parameter('p0', 0.01)                                         # (rad/s)², eq. 8
        self.declare_parameter('p1', 0.0)                                          # (rad/s)² per step
        self.declare_parameter('gyro_noise', [0.0011, 0.0007, 0.0010])             # rad/s, Σ_gyr std
        self.declare_parameter('cpu_core', -1)                                     # -1 = not pinned
        self.declare_parameter('tag_calibration_file', '')                         # track_calib.json
        self.declare_parameter('vision_gain', 0.2)                                 # 0 = no image feedback
        self.declare_parameter('vision_deadband', 12.0)                            # px
        self.declare_parameter('vision_max_rate', 30.0)                            # deg/s

        self.period = self.param('control_period')
        if self.period <= 0:
            raise ValueError('control_period must be > 0')
        delay = self.optional('actuation_delay')
        self.has_delay = delay is not None
        axes = [a.strip().lower() for a in self.param('axes')]
        if not axes or any(a not in JOINTS for a in axes) or len(set(axes)) != len(axes):
            raise ValueError(f'axes must be a non-empty subset of {JOINTS}, got {axes}')

        from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
        try:
            models_dir = f'{get_package_share_directory("gimbal_predictor")}/models'
        except PackageNotFoundError:
            models_dir = ''
        self.R_BA, self.R_BA_source = load_R_BA(self.param('mounting_file').strip(),
                                                self.param('model').strip(), models_dir)
        R_GB = rot_z(math.radians(self.param('gimbal_yaw_in_base'))).T
        self.cfg = ControlConfig(
            R_GB=R_GB,
            q_limit=np.radians(self.param('joint_limits')),
            rate_limit=np.radians(self.param('rate_limit')),
            accel_limit=np.radians(self.param('accel_limit')),
            follow_limit=math.radians(self.param('follow_limit')),
            actuation_delay=np.asarray(delay if self.has_delay else [0.0], dtype=float),
            enabled=tuple(j in axes for j in JOINTS),
            innovation_gain=self.param('innovation_gain'),
            damping=self.param('damping'),
            axis_order=self.param('axis_order'))
        self.sigma2 = np.square(np.broadcast_to(np.asarray(self.param('gyro_noise'), dtype=float), (3,)))
        self.p0, self.p1 = self.param('p0'), self.param('p1')
        self.imu_timeout = self.param('imu_timeout')
        self.dry_run = self.param('dry_run')
        self.vision = self.load_vision()

        self.mode = self.param('mode')
        reason = self.mode_problem(self.mode)
        if reason:
            raise ValueError(reason)
        self.add_on_set_parameters_callback(self.on_set_parameters)

        self.lock = threading.Lock()
        self.imu_latest = None                  # (t, omega_B)
        self.imu_buf = deque(maxlen=IMU_BUFFER)
        self.imu_event = threading.Event()
        self.lookahead = None
        self.n_predictions = 0
        self.stop_event = threading.Event()
        self.failed = None

        self.pub = self.create_publisher(GimbalControlState, '/gimbal/control_state', 50)
        self.create_subscription(Imu, '/gimbal/imu_a', self.on_imu, 50)
        self.create_subscription(BaseMotionCandidates, '/gimbal/prediction', self.on_prediction, 10)
        self.create_subscription(TagObservation, '/gimbal/tag', self.on_tag, 10)

        self.thread = threading.Thread(target=self.run, name='control_loop', daemon=True)
        self.thread.start()
        self.get_logger().info(
            f'gimbal_control: period {self.period} s, mode {self.mode}, axes {", ".join(axes)}, '
            f'T_a {"[" + ", ".join(f"{d * 1e3:.0f}" for d in delay) + "] ms" if self.has_delay else "not set"}, '
            f'K {list(self.cfg.innovation_gain)}, R_BA from {self.R_BA_source}'
            + (f', image feedback gain {self.param("vision_gain")}' if self.vision else ', no image feedback')
            + (', DRY RUN (no CAN)' if self.dry_run else ''))

    # ---------------------------------------------------------------- parameters

    def param(self, name):
        """Parameter value; a TBD parameter that is not set raises with a hint."""
        try:
            return self.get_parameter(name).value
        except ParameterUninitializedException:
            raise ValueError(f'parameter {name!r} is not set (gimbal_bringup/config/gimbal.yaml)') from None

    def optional(self, name):
        try:
            return self.get_parameter(name).value
        except ParameterUninitializedException:
            return None

    def mode_problem(self, mode):
        if mode not in MODES:
            return f'mode must be one of {MODES}, got {mode!r}'
        if mode == PREDICTION_ASSISTED and not self.has_delay:
            return 'prediction_assisted needs actuation_delay (T_a, gimbal.yaml)'
        return None

    def on_set_parameters(self, params):
        for p in params:
            if p.name == 'mode':
                reason = self.mode_problem(p.value)
                if reason:
                    return SetParametersResult(successful=False, reason=reason)
            else:
                return SetParametersResult(successful=False, reason=f'{p.name} is fixed at start; only mode can change')
        for p in params:
            if p.name == 'mode' and p.value != self.mode:
                self.mode = p.value
                self.get_logger().info(f'mode -> {self.mode}')
        return SetParametersResult(successful=True)

    # ---------------------------------------------------------------- inputs

    def on_imu(self, msg):
        w = msg.angular_velocity
        sample = (to_sec(msg.header.stamp), self.R_BA @ np.array((w.x, w.y, w.z)))
        with self.lock:
            self.imu_latest = sample
            self.imu_buf.append(sample)
            if self.lookahead is not None:
                self.lookahead.add_gyro(*sample)
        self.imu_event.set()

    def load_vision(self):
        """VisionFeedback from the tracking calibration, or None (gain 0, no file, or unreadable file)."""
        gain, path = self.param('vision_gain'), self.param('tag_calibration_file').strip()
        if gain <= 0:
            return None
        if not path:
            self.get_logger().warn('vision_gain > 0 but no tag_calibration_file: no image feedback')
            return None
        try:
            with open(os.path.expanduser(path)) as f:
                J = json.load(f)['J']
            return VisionFeedback(J, self.param('joint_signs')[:2], gain=gain,
                                  deadband=self.param('vision_deadband'),
                                  max_rate=math.radians(self.param('vision_max_rate')))
        except (OSError, ValueError, KeyError) as e:
            self.get_logger().warn(f'tag calibration {path} not usable ({e}): no image feedback')
            return None

    def on_tag(self, msg):
        if self.vision is None:
            return
        offset = (msg.dx, msg.dy) if msg.detected else None
        with self.lock:
            self.vision.on_tag(to_sec(msg.header.stamp), offset)

    def on_prediction(self, msg):
        m, f = msg.num_samples, msg.horizon
        if m < 1 or f < 1 or msg.dt <= 0 or len(msg.angular_velocity) != m * f * 3:
            self.get_logger().warn('malformed /gimbal/prediction ignored', throttle_duration_sec=5.0)
            return
        t_k = to_sec(msg.header.stamp)
        try:
            la = Lookahead(t_k, msg.dt, np.asarray(msg.angular_velocity).reshape(m, f, 3),
                           self.sigma2, self.p0, self.p1)
        except ValueError as e:
            self.get_logger().warn(f'/gimbal/prediction ignored: {e}', throttle_duration_sec=5.0)
            return
        age = self.now() - t_k
        if age < -FUTURE_TOLERANCE:
            self.get_logger().warn(f'prediction stamped {-age * 1e3:.0f} ms in the future: are the Pis synced '
                                   '(chrony)? Ignored', throttle_duration_sec=5.0)
            return
        # Weight with the samples that arrived before the prediction (eq. 8). Outside the lock, so the
        # control tick never waits for this: only this executor thread writes imu_buf, and on_imu
        # cannot run meanwhile (single-threaded executor).
        for t, w in self.imu_buf:
            la.add_gyro(t, w)
        with self.lock:
            self.lookahead = la
            self.n_predictions += 1

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    # ---------------------------------------------------------------- loop

    def run(self):
        log = self.get_logger()
        bus = None
        try:
            core = self.param('cpu_core')
            if core >= 0:
                os.sched_setaffinity(0, {core})          # this thread only
            while not self.imu_event.wait(IMU_WAIT):     # motors not enabled yet: waiting is safe
                if self.stop_event.is_set():
                    return
                log.warn('waiting for IMU A on /gimbal/imu_a (is imu_node running?); motors not enabled yet')
            if self.dry_run:
                motors, q0 = None, np.zeros(3)
            else:
                from gimbal_control import jc2804
                from gimbal_control.motors import GimbalMotors
                bus = jc2804.open_bus(self.param('can_channel'))
                motors = GimbalMotors(bus, self.param('motor_ids'), self.param('joint_signs'),
                                      math.radians(self.param('follow_abort')))
                q0 = np.array(motors.enable())
            try:
                controller = Controller(self.cfg, q0)
            except ValueError as e:
                raise RuntimeError(f'{e}: home the gimbal first') from None
            log.info('control loop running: ' + ', '.join(f'{j} {math.degrees(a):+.1f}' for j, a in zip(JOINTS, q0))
                     + ' deg')
            self.loop(controller, motors, q0)
        except Exception as e:     # noqa: BLE001  (any failure: stop sending, the motors hold)
            self.failed = e
            log.error(f'control loop stopped: {e}. The motors keep holding their last setpoint '
                      '(cut the 12 V to release them).')
        finally:
            if bus is not None:
                bus.shutdown()

    def loop(self, controller, motors, q0):
        log = self.get_logger()
        q_meas = np.array(q0, dtype=float)
        stats = {'ticks': 0, 'overruns': 0, 'pred': 0, 'stale': 0, 'compute': 0.0, 'can': 0.0}
        imu_ok, next_report = True, time.monotonic() + REPORT_EVERY
        t_prev = next_tick = time.monotonic()
        while not self.stop_event.is_set():
            t0 = time.monotonic()
            dt = self.period if stats['ticks'] == 0 else min(max(t0 - t_prev, 1e-4), 2.0 * self.period)
            t_prev = t0
            now = self.now()
            with self.lock:
                imu = self.imu_latest
                if imu is not None and now - imu[0] > self.imu_timeout:
                    imu = None
                fb = None
                if self.vision is not None and imu is not None:   # stale IMU: everything holds
                    fb = np.zeros(3)
                    fb[[YAW, PITCH]] = self.vision.rates(now, dt)
                sig = controller.step(now, dt, self.mode, imu, self.lookahead, q_meas, fb)
            t1 = time.monotonic()
            if motors is None:
                q_meas = controller.q_ref.copy()
            else:
                for i, q in motors.command(controller.q_ref, controller.idx).items():
                    q_meas[i] = q
            t2 = time.monotonic()
            self.publish(now, sig, t1 - t0, t2 - t1)

            if sig.imu_valid != imu_ok:      # one call site per severity (rclpy requires it)
                if sig.imu_valid:
                    log.info('IMU A back')
                else:
                    log.warn('IMU A stale: holding')
                imu_ok = sig.imu_valid
            stats['ticks'] += 1
            stats['pred'] += sig.prediction_used
            stats['stale'] += not sig.imu_valid
            stats['compute'] = max(stats['compute'], t1 - t0)
            stats['can'] = max(stats['can'], t2 - t1)
            if t2 >= next_report:
                n = max(stats['ticks'], 1)
                with self.lock:
                    n_pred, self.n_predictions = self.n_predictions, 0
                log.info(f'{self.mode}: {n} ticks, {stats["overruns"]} overruns, prediction used '
                         f'{100.0 * stats["pred"] / n:.0f} % ({n_pred / REPORT_EVERY:.1f} predictions/s), IMU stale '
                         f'{100.0 * stats["stale"] / n:.0f} %, max compute {stats["compute"] * 1e3:.1f} ms, '
                         f'max CAN {stats["can"] * 1e3:.1f} ms; q_ref '
                         + ' '.join(f'{math.degrees(a):+.1f}' for a in controller.q_ref) + ' deg')
                stats = dict.fromkeys(stats, 0)
                stats['compute'] = stats['can'] = 0.0
                next_report = t2 + REPORT_EVERY

            next_tick += self.period
            wait = next_tick - time.monotonic()
            if wait < 0:
                stats['overruns'] += 1
                next_tick = time.monotonic()
            else:
                self.stop_event.wait(wait)

    def publish(self, now, sig, compute, can):
        m = GimbalControlState()
        m.header.stamp = Time(nanoseconds=int(round(now * 1e9))).to_msg()
        m.header.frame_id = 'gimbal_base'
        m.mode = self.mode
        m.imu_valid, m.prediction_used = bool(sig.imu_valid), bool(sig.prediction_used)
        m.imu_age, m.prediction_age = float(sig.imu_age), float(sig.prediction_age)
        m.effective_sample_size = float(sig.ess)
        m.omega_imu, m.omega_pred_now = vec3(sig.omega_imu), vec3(sig.omega_pred_now)
        m.omega_ff = [vec3(r) for r in sig.omega_ff]
        for name in ('q', 'q_ref', 'q_dot_imu', 'q_dot_ff', 'q_dot_fb', 'q_dot_cmd'):
            setattr(m, name, [float(x) for x in getattr(sig, name)])
        m.compute_time, m.can_time = float(compute), float(can)
        self.pub.publish(m)

    def stop_motors(self):
        """Safe stop (F10): stop sending, so the motors hold their last setpoint (position mode;
        the drivers have no disable command that is verified). Called on shutdown."""
        self.stop_event.set()
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)


def main(args=None):
    sys.setswitchinterval(GIL_SWITCH)
    rclpy.init(args=args)
    node = ControlNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):    # Ctrl-C / SIGINT from ros2 launch
        pass
    finally:
        node.stop_motors()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
