"""Predictor node (ARCHITECTURE.md 4.2).

Runs in its own process on a slower clock than gimbal_control, so that
inference never blocks the control loop.

At each step it takes the latest executed command u_k from /base_command
(stamp t_k), rolls out eq. (6) over F steps and publishes it on
/gimbal/physical_prediction. Whether the command is current is judged by when
it arrived here, which works even if the two Pis' clocks differ. With a model,
u_k is the newest command that IMU A already covers (context.covered_command):
on the robot Pi the commands are local and IMU A arrives later over the cable.

The parameter `model` selects the residual network (eq. 7):

- a model name (a folder in share/gimbal_predictor/models) or a path to a model
  folder: the context C_k is built as in training (gimbal_predictor.context),
  the rollout starts from v (/odom) and the newest IMU A yaw rate, and the M
  candidate trajectories (rollout + sampled residuals) go to /gimbal/prediction.
  The model's training settings (dt, F, tau, H, L, timeouts, R_BA) are used.
  The IMU A context compares gimbal Pi stamps with t_k, so the Pis must be
  chrony-synced.
- 'none' or '': physical model only, started from the Kobuki gyro; the
  /odom and gyro stamps are then only compared with t_k (all robot Pi).

Inference can take longer than the input periods. The subscriptions run in their
own callback group on a second executor thread (ONNX Runtime releases the GIL),
so the histories stay current while the network runs; a lock guards them.
"""
import math
import threading
import time

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Twist, TwistStamped, Vector3
from gimbal_interfaces.msg import BaseMotionCandidates, BaseMotionPrediction
from nav_msgs.msg import Odometry
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.exceptions import ParameterUninitializedException
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import Imu

from gimbal_predictor.context import ContextError, build_context, covered_command
from gimbal_predictor.history import History
from gimbal_predictor.physical_model import rollout
from gimbal_predictor.residual_model import ResidualModel, find_model

HISTORY_LEN = 100  # samples per state signal, about 2 s at 50 Hz
NO_MODEL = ('', 'none')


def to_sec(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def stamped_command(t, u):
    """TwistStamped with stamp t [s] and u = (v_cmd, w_cmd), as /base_command carried it."""
    msg = TwistStamped(twist=Twist())
    sec = math.floor(t)
    msg.header.stamp.sec = sec
    msg.header.stamp.nanosec = min(int(round((t - sec) * 1e9)), 999_999_999)
    msg.twist.linear.x, msg.twist.angular.z = float(u[0]), float(u[1])
    return msg


class PredictorNode(Node):

    def __init__(self):
        super().__init__('predictor')
        # TBD values (ARCHITECTURE.md 5.3) have no default: set them in gimbal_bringup/config/gimbal.yaml.
        self.declare_parameter('predictor_period', Parameter.Type.DOUBLE)   # s
        self.declare_parameter('horizon_dt', Parameter.Type.DOUBLE)         # s, = Δt (physical only)
        self.declare_parameter('horizon_steps', Parameter.Type.INTEGER)     # F (physical only)
        self.declare_parameter('tau_v', Parameter.Type.DOUBLE)              # s, measured
        self.declare_parameter('tau_omega', Parameter.Type.DOUBLE)          # s, measured
        # A command received longer ago than this is not used (base_command publishes at 50 Hz).
        self.declare_parameter('command_timeout', 0.2)                      # s
        # The state samples used must be at most this much older than t_k (physical only).
        self.declare_parameter('state_timeout', 0.1)                        # s
        # Residual network: model folder name, path, or 'none'.
        self.declare_parameter('model', 'none')
        self.declare_parameter('num_samples', Parameter.Type.INTEGER)       # M, flow models only
        self.declare_parameter('inference_threads', 2)                      # ONNX Runtime intra-op threads
        self.declare_parameter('seed', -1)                                  # noise seed, -1 = random
        self.declare_parameter('imu_topic', '/gimbal/imu_a')                # calibrated IMU A, sensor frame
        # IMU A mounting R_BA: '' = the model's (model.yaml), or a YAML file of imu_mounting.py with R_BA.
        self.declare_parameter('mounting_file', '')

        period = self.param('predictor_period')
        self.command_timeout = self.param('command_timeout')
        self.model = self.load_model(self.param('model').strip())
        if self.model is None:
            self.dt, self.steps = self.param('horizon_dt'), self.param('horizon_steps')
            self.tau_v, self.tau_w = self.param('tau_v'), self.param('tau_omega')
            self.state_timeout = self.param('state_timeout')
        else:
            self.use_model_settings()
        if self.dt <= 0.0 or self.steps < 1 or self.tau_v <= 0.0 or self.tau_w <= 0.0:
            raise ValueError('horizon_dt, horizon_steps, tau_v and tau_omega must be positive')

        # Latest executed command u_k (robot Pi stamp) and when it arrived here (local clock).
        self.command = None     # TwistStamped
        self.command_rx = None  # rclpy Time
        self.odom_v = History(HISTORY_LEN)
        self.lock = threading.Lock()   # inputs above and below, written by the subscriptions
        inputs = MutuallyExclusiveCallbackGroup()
        sub = lambda *a: self.create_subscription(*a, callback_group=inputs)  # noqa: E731
        sub(TwistStamped, '/base_command', self.on_base_command, 10)
        sub(Odometry, '/odom', self.on_odom, 10)
        self.pub = self.create_publisher(BaseMotionPrediction, '/gimbal/physical_prediction', 10)
        if self.model is None:
            self.gyro_w = History(HISTORY_LEN)
            sub(Imu, '/sensors/imu_data', self.on_gyro, 10)
        else:
            spec = self.model.spec
            self.commands = History(spec.cmd_history + 50)
            self.imu = History(spec.history + 100)
            sub(Imu, self.param('imu_topic'), self.on_imu_a, 50)
            self.pub_candidates = self.create_publisher(BaseMotionCandidates, '/gimbal/prediction', 10)

        self.timer = self.create_timer(period, self.step, callback_group=MutuallyExclusiveCallbackGroup())
        self.get_logger().info(
            f'predictor started: period {period} s, horizon {self.steps} x {self.dt} s, '
            f'tau_v {self.tau_v} s, tau_omega {self.tau_w} s, ' + self.model_summary())

    # ---------------------------------------------------------------- setup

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

    def load_model(self, selection):
        if selection.lower() in NO_MODEL:
            return None
        models_dir = f'{get_package_share_directory("gimbal_predictor")}/models'
        model = ResidualModel(find_model(selection, models_dir), threads=self.param('inference_threads'))
        if model.deterministic:
            self.num_samples = 1
        else:
            self.num_samples = self.param('num_samples')
            if self.num_samples < 1:
                raise ValueError('num_samples must be >= 1')
        mounting_file = self.param('mounting_file').strip()
        if mounting_file:
            model.use_mounting_file(mounting_file)
        seed = self.param('seed')
        self.rng = np.random.default_rng(None if seed < 0 else seed)
        return model

    def use_model_settings(self):
        """The rollout and the context must match training: take dt, F, tau and timeouts from the model."""
        m = self.model
        self.dt, self.steps, self.tau_v, self.tau_w = m.dt, m.horizon, m.tau_v, m.tau_omega
        self.state_timeout = m.spec.state_timeout
        for name, used in (('horizon_dt', m.dt), ('horizon_steps', m.horizon),
                           ('tau_v', m.tau_v), ('tau_omega', m.tau_omega), ('state_timeout', self.state_timeout)):
            value = self.optional(name)
            if value is not None and not np.isclose(value, used):
                self.get_logger().warn(f'{name} = {value} is ignored: model {m.name!r} was trained with {used}')

    def model_summary(self):
        if self.model is None:
            return 'model none (physical only, start state from the Kobuki gyro)'
        m = self.model
        kind = 'deterministic' if m.deterministic else f'flow, N {m.meta["num_steps"]}, M {self.num_samples}'
        return f'model {m.name!r} ({m.meta["model"]}, {kind}) from {m.directory}, R_BA from {m.R_BA_source}'

    # ---------------------------------------------------------------- inputs

    def on_base_command(self, msg):
        rx = self.get_clock().now()
        with self.lock:
            self.command, self.command_rx = msg, rx
            if self.model is not None:
                self.commands.add(to_sec(msg.header.stamp), (msg.twist.linear.x, msg.twist.angular.z))

    def on_odom(self, msg):
        with self.lock:
            self.odom_v.add(to_sec(msg.header.stamp), msg.twist.twist.linear.x)

    def on_gyro(self, msg):
        with self.lock:
            self.gyro_w.add(to_sec(msg.header.stamp), msg.angular_velocity.z)

    def on_imu_a(self, msg):
        w = msg.angular_velocity
        w_B = self.model.R_BA @ (w.x, w.y, w.z)
        with self.lock:
            self.imu.add(to_sec(msg.header.stamp), w_B)

    def current_command(self):
        """Latest command, or None if none arrived within command_timeout (local time)."""
        if self.command is None:
            return None
        age = (self.get_clock().now() - self.command_rx).nanoseconds * 1e-9
        return self.command if age <= self.command_timeout else None

    def state_at(self, history, t_k, name):
        """Value of the newest sample at or before t_k, or None (with a warning) if missing or too old."""
        sample = history.at_or_before(t_k)
        if sample is None or t_k - sample[0] > self.state_timeout:
            self.get_logger().warn(f'no {name} sample within {self.state_timeout} s before the command, '
                                   'skipping prediction', throttle_duration_sec=5.0)
            return None
        return sample[1]

    # ---------------------------------------------------------------- step

    def step(self):
        with self.lock:
            command = self.current_command()
            if command is None:
                self.get_logger().warn('no current /base_command, skipping prediction',
                                       throttle_duration_sec=5.0)
                return
            t_k = to_sec(command.header.stamp)
            if self.model is None:
                v0 = self.state_at(self.odom_v, t_k, '/odom')
                w0 = self.state_at(self.gyro_w, t_k, 'gyro')
            else:
                try:
                    t_k, u_k = covered_command(self.commands, self.imu, self.model.imu_period, self.state_timeout)
                    command = stamped_command(t_k, u_k)
                    context, v0, w0 = build_context(t_k, self.commands, self.odom_v, self.imu, self.model.spec)
                except ContextError as e:
                    self.get_logger().warn(f'no context: {e}, skipping prediction', throttle_duration_sec=5.0)
                    return
                self.check_imu_rate()
        if v0 is None or w0 is None:
            return
        v_cmd, w_cmd = command.twist.linear.x, command.twist.angular.z
        _, accel, omega = rollout(v0, w0, v_cmd, w_cmd, self.tau_v, self.tau_w, self.dt, self.steps)
        self.publish(command, v0, w0, accel, omega)
        if self.model is None:
            return

        noise = None
        if not self.model.deterministic:
            noise = self.rng.standard_normal((self.num_samples, self.steps, 3), dtype=np.float32)
        t0 = time.perf_counter()
        residual = self.model.sample(context, noise)
        elapsed = time.perf_counter() - t0
        if elapsed > self.timer.timer_period_ns * 1e-9:
            self.get_logger().warn(f'inference took {elapsed * 1e3:.1f} ms, longer than the predictor period',
                                   throttle_duration_sec=5.0)
        self.publish_candidates(command, v0, w0, omega[None] + residual, elapsed)

    def check_imu_rate(self):
        """The IMU history is taken by sample index, so the IMU A rate must match training."""
        stamps, _ = self.imu.last_n_at_or_before(float('inf'), self.model.spec.history)
        period = float(np.median(np.diff(stamps)))
        if abs(period - self.model.imu_period) > 0.2 * self.model.imu_period:
            self.get_logger().warn(f'IMU A sample period {period * 1e3:.1f} ms, model trained with '
                                   f'{self.model.imu_period * 1e3:.1f} ms', throttle_duration_sec=5.0)

    def publish(self, command, v0, w0, accel, omega):
        msg = BaseMotionPrediction()
        msg.header.stamp = command.header.stamp
        msg.header.frame_id = 'base_footprint'
        msg.dt = float(self.dt)
        msg.command = command.twist
        msg.initial_state.linear.x = float(v0)
        msg.initial_state.angular.z = float(w0)
        msg.linear_acceleration = [Vector3(x=float(a[0]), y=float(a[1]), z=float(a[2])) for a in accel]
        msg.angular_velocity = [Vector3(x=float(w[0]), y=float(w[1]), z=float(w[2])) for w in omega]
        self.pub.publish(msg)

    def publish_candidates(self, command, v0, w0, candidates, elapsed):
        msg = BaseMotionCandidates()
        msg.header.stamp = command.header.stamp
        msg.header.frame_id = 'base_footprint'
        msg.model = self.model.name
        msg.dt = float(self.dt)
        msg.horizon = int(candidates.shape[1])
        msg.num_samples = int(candidates.shape[0])
        msg.command = command.twist
        msg.initial_state.linear.x = float(v0)
        msg.initial_state.angular.z = float(w0)
        msg.angular_velocity = candidates.ravel().tolist()
        msg.inference_time = float(elapsed)
        self.pub_candidates.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = PredictorNode()
    executor = MultiThreadedExecutor(num_threads=2)   # inputs + step, see the module docstring
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
