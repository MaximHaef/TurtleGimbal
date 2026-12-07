"""The three gimbal motors in joint coordinates (rad), on top of the JC2804 driver (motor degrees).

Joint angle = sign * (reported position - zero), with zero = the multiple of 360 deg nearest to the
position at enable (jc2804.turn_offset). Position mode only (the only mode verified on the
hardware). A motor that is not commanded keeps holding its last target; there is no software
disable, so the emergency stop is cutting the 12 V (tools/gimbal_can/README.md).
"""
import math

from gimbal_control import jc2804 as jc
from gimbal_control.kinematics import PITCH, ROLL, YAW

NAMES = ('yaw', 'pitch', 'roll')


class GimbalMotors:

    def __init__(self, bus, motor_ids, signs, follow_abort):
        """motor_ids, signs: per joint (yaw, pitch, roll); follow_abort: rad. Abort if a motor
        is farther than this from its target."""
        if len(motor_ids) != 3 or len(signs) != 3 or any(abs(s) != 1 for s in signs):
            raise ValueError('motor_ids and signs need 3 values (yaw, pitch, roll), signs ±1')
        self.bus, self.ids, self.signs = bus, [int(i) for i in motor_ids], [float(s) for s in signs]
        self.follow_abort_deg = math.degrees(follow_abort)
        self.zero = [None] * 3

    def enable(self):
        """Enable all three where they are (roll first: it is unbalanced). Returns q (rad)."""
        q = [0.0] * 3
        for i in (ROLL, PITCH, YAW):
            raw = jc.enable_hold(self.bus, self.ids[i])
            self.zero[i] = jc.turn_offset(raw)
            q[i] = math.radians(self.signs[i] * (raw - self.zero[i]))
        return q

    def command(self, q_ref, joints):
        """Send the setpoints of `joints` (indices) and return their measured angles {i: rad}.
        Raises jc.Abort on a missing reply or a follow error above the abort limit."""
        out = {}
        for i in joints:
            cmd = self.zero[i] + self.signs[i] * math.degrees(q_ref[i])
            pos = jc.send(self.bus, self.ids[i], jc.absolute(cmd))
            if pos is None:
                raise jc.Abort(f'{NAMES[i]}: no reply')
            if abs(pos - cmd) > self.follow_abort_deg:
                raise jc.Abort(f'{NAMES[i]}: at {self.signs[i] * (pos - self.zero[i]):.1f} deg but target '
                               f'{math.degrees(q_ref[i]):.1f} deg')
            out[i] = math.radians(self.signs[i] * (pos - self.zero[i]))
        return out
