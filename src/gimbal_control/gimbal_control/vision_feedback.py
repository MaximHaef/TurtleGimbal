"""Image feedback from the AprilTag offset: q̇_fb of eq. (10) for yaw and pitch (Paper_changes.md §12).

Pure numpy, no ROS. Ported from tools/gimbal_can/imu_stab.VisionFeedback, which ran on the hardware
with the IMU feedforward on 2026-12-05 (tag centred, drift removed, gain 0.2).

Each new frame with a tag gives the joint correction that would centre it,
    d = -inv(J_joint) @ [dx, dy],    J_joint = J_motor * joint signs (px per joint degree),
J_motor from the tracking calibration (tools/gimbal_can/tag_track.calibrate, px per motor degree,
rows dx dy, columns yaw pitch). Between frames the feedback rate is
    q̇_fb = clip(k * (d - (a(t) - a(t_f))), ±max_rate),    k = 10 * gain [1/s],
with a(t) the correction applied so far (the integral of q̇_fb) and t_f the frame's exposure time.
Subtracting what was applied since the frame was taken keeps the camera latency from causing
overshoot. Within the deadband, or without a tag, d = 0 (no correction).

Times are seconds of one clock (the gimbal Pi's ROS clock: tick time and /gimbal/tag stamps).
"""
from collections import deque

import numpy as np


class VisionFeedback:

    def __init__(self, J_motor, joint_signs, gain=0.2, deadband=12.0, max_rate=np.radians(30.0), history=200):
        """J_motor: 2x2 px per motor degree; joint_signs: (yaw, pitch), joint = sign * motor;
        gain: k = 10*gain [1/s]; deadband: px; max_rate: rad/s; history: ticks kept for the lookup."""
        J = np.asarray(J_motor, dtype=float) * np.asarray(joint_signs, dtype=float)[:2]
        if J.shape != (2, 2) or abs(np.linalg.det(J)) < 1e-6:
            raise ValueError('J_motor must be an invertible 2x2 matrix (px per deg)')
        if gain < 0 or deadband < 0 or max_rate <= 0:
            raise ValueError('gain and deadband must be >= 0, max_rate > 0')
        self.Jinv = np.linalg.inv(J)                     # joint deg per px
        self.k, self.deadband, self.max_rate_deg = 10.0 * gain, deadband, np.degrees(max_rate)
        self.pending = np.zeros(2)       # deg, correction wanted at the newest frame
        self.at_frame = np.zeros(2)      # deg, applied (cumulative) when that frame was exposed
        self.applied = np.zeros(2)       # deg, applied correction, cumulative
        self.hist = deque(maxlen=history)
        self.frame = None                # newest unprocessed frame: (stamp, offset px or None)
        self.offset = None               # (dx, dy) of the newest processed frame, None without a tag

    def on_tag(self, stamp, offset):
        """A processed camera frame: exposure time [s] and the tag offset (dx, dy) [px] or None."""
        self.frame = (float(stamp), None if offset is None else np.asarray(offset, dtype=float))

    def applied_at(self, t):
        for th, a in reversed(self.hist):
            if th <= t:
                return a
        return self.hist[0][1] if self.hist else self.applied.copy()

    def rates(self, now, dt):
        """Feedback rates (yaw, pitch) [rad/s] for the tick at `now` with period dt; applies them."""
        if self.frame is not None:
            stamp, e = self.frame
            self.frame = None
            self.offset = e
            if e is None:                # tag lost: stop correcting, keep what was applied
                self.pending, self.at_frame = np.zeros(2), self.applied.copy()
            else:
                self.pending = -self.Jinv @ e if np.hypot(*e) >= self.deadband else np.zeros(2)
                self.at_frame = self.applied_at(stamp).copy()
        r = np.clip(self.k * (self.pending - (self.applied - self.at_frame)), -self.max_rate_deg, self.max_rate_deg)
        self.applied = self.applied + r * dt
        self.hist.append((now, self.applied.copy()))
        return np.radians(r)
