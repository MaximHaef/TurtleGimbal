"""Makes the ROS package `gimbal_control` importable from the tools without building it.

Uses a copy next to this file (as on the gimbal Pi: ~/gimbal_can/gimbal_control/ holds
__init__.py, jc2804.py, kinematics.py, imu.py, imu_calibration.py) or the repo layout
(../../src/gimbal_control). Import this module before `gimbal_control`.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(HERE, '..', '..', 'src', 'gimbal_control'), HERE):
    if os.path.isdir(_p) and os.path.abspath(_p) not in sys.path:
        sys.path.insert(0, os.path.abspath(_p))
