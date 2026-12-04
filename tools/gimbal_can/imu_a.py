"""Shared helpers for the scripts that use IMU A and the gimbal kinematics (kin_view, imu_stab).

- Makes `gimbal_control` importable: from a copy next to this file (as on the gimbal Pi, where
  ~/gimbal_can/gimbal_control/ holds kinematics.py, imu.py, imu_calibration.py, __init__.py) or
  from the repo layout (../../src/gimbal_control).
- ImuA: IMU A read directly over I2C with the same reader as imu_node, gyro calibrated and rotated
  into the base frame B with ᴮR_A (ARCHITECTURE.md §5.3).
- Joint conventions measured on the hardware on 2026-12-04 (kin_view test 1): motor ID per joint
  and the sign from motor degrees to the joint angle (right-hand rule, x forward, y left, z up).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(HERE, '..', '..', 'src', 'gimbal_control'), HERE):
    if os.path.isdir(_p):
        sys.path.insert(0, os.path.abspath(_p))

from gimbal_control.kinematics import PITCH, ROLL, YAW, rot_z  # noqa: E402

NODE_OF = {YAW: 1, PITCH: 3, ROLL: 2}   # q index -> motor ID
JOINT_SIGNS = (1.0, -1.0, 1.0)          # yaw, pitch, roll: joint angle = sign * motor angle
# ᴮR_A from ARCHITECTURE.md §5.3 (imu_mounting.py, 2026-12-01), rounded there; orthonormalised.
R_BA_ARCH = [[-0.999, 0.049, -0.012], [-0.020, -0.150, 0.988], [0.046, 0.987, 0.151]]
# Gimbal mounting on the robot: the gimbal base frame G (x = where the camera looks at yaw 0, z up)
# turned about z relative to the robot base frame B (x = Kobuki forward). On 2026-12-04 the camera
# at yaw 0 looked to the Kobuki's RIGHT, i.e. G x = -B y: -90 deg. The kinematics work in G
# (ω_G = ᴳR_B ω_B). Found because pitch reacted to left/right tilts. Change it if the gimbal is
# mounted differently.
GIMBAL_YAW_IN_B_DEG = -90.0
DEFAULT_CALIBRATION = '/home/user/TurtleGimbal/src/gimbal_bringup/config/imu_a_calibration.yaml'


def orthonormal(R):
    u, _, vt = np.linalg.svd(np.asarray(R, dtype=float))
    R = u @ vt
    if np.linalg.det(R) < 0:
        raise ValueError('mounting matrix is not a rotation')
    return R


class ImuA:
    """IMU A on the gimbal base. omega_B(): latest gyro in rad/s in the robot base frame B;
    omega_G(): the same in the gimbal base frame G (what the kinematics use). None if stale."""

    def __init__(self, bus=3, address=0x4B, calibration='', R_BA=None, max_age=0.2,
                 gimbal_yaw_in_B_deg=GIMBAL_YAW_IN_B_DEG):
        from gimbal_control.imu import ImuReader, open_bno08x
        from gimbal_control.imu_calibration import ImuCalibration
        self.calib = ImuCalibration.load(calibration) if calibration else ImuCalibration()
        self.R_BA = orthonormal(R_BA_ARCH if R_BA is None else R_BA)
        self.max_age = max_age
        self.R_GB = rot_z(np.radians(gimbal_yaw_in_B_deg)).T
        self.reader = ImuReader(open_bno08x(bus, address, 0.01, accel=False))
        self.reader.start()

    def omega_B(self):
        latest = self.reader.latest()
        age = self.reader.age()
        if latest is None or age is None or age > self.max_age:
            return None
        return self.R_BA @ self.calib.gyro(latest[1].gyro)

    def omega_G(self):
        w = self.omega_B()
        return None if w is None else self.R_GB @ w

    def stop(self):
        self.reader.stop()
