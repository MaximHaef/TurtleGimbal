"""JC2804 gimbal motors over CAN (CANable 2.0, candleLight firmware, socketcan `can0`).

Moved unchanged from tools/gimbal_can/gimbal_home.py (verified on the hardware 2026-12-03/04) so
that the ROS nodes and the tools share one driver.

Protocol (vendor STM32 example; only these commands are verified on this hardware):
- request 0x600 + ID, reply 0x580 + ID, standard 11-bit IDs, 1 Mbit/s
- closed loop on:      2B 00 A2 00 00 01 00 00
- absolute position:   23 00 23 00 + int32 big-endian, 0.01 deg
- relative 0 (status): 23 00 25 00 00 00 00 00 = read the position without moving
- every command is answered with 2A + position (int24 BE, 0.01 deg) + velocity + current

Motors power up limp; enable_hold() preloads the target with the current position so enabling
does not jump. After a power cycle a motor can report its position one turn off; joint_angle()
and home() handle that (turn_offset).

Angles here are motor degrees, as the motors report them. Joint angles in the kinematics' sign
convention are sign * joint_angle(pos) (signs in tools/gimbal_can/imu_a.py, JOINT_SIGNS).
Emergency stop = cut the 12 V. If the 12 V is cut while a script polls, the socketcan TX queue
fills ("No buffer space available"): send() then returns None; replug the CANable.
"""
import threading
import time

import can

NAMES = {1: 'yaw', 2: 'roll', 3: 'pitch'}     # motor ID -> joint (axis order yaw -> roll -> pitch)
CLOSED_LOOP = [0x2B, 0x00, 0xA2, 0x00, 0x00, 0x01, 0x00, 0x00]
STEP_PERIOD = 0.02          # s between ramp targets
JUMP_DEG = 15.0             # abort if the motor is this far from its target
TOLERANCE_DEG = 1.0         # final position after homing must be within this of zero
REPLY_TIMEOUT = 0.2         # s
BUS_LOCK = threading.Lock()  # one request/reply at a time when several threads share the bus


class Abort(Exception):
    pass


def open_bus(channel='can0'):
    """The CAN bus as configured on the gimbal Pi (socketcan, bitrate set by the OS)."""
    return can.Bus(interface='socketcan', channel=channel)


def absolute(deg):
    return [0x23, 0x00, 0x23, 0x00] + list(int(round(deg * 100)).to_bytes(4, 'big', signed=True))


def relative_zero():
    return [0x23, 0x00, 0x25, 0x00, 0, 0, 0, 0]


def parse_position(data):
    """Position in deg from a 2A reply, or None if it is not one."""
    if len(data) < 4 or data[0] != 0x2A:
        return None
    return int.from_bytes(bytes(data[1:4]), 'big', signed=True) / 100.0


def send(bus, node, data):
    """Send one command and return the reported position in deg, or None if no reply."""
    with BUS_LOCK:
        while bus.recv(timeout=0) is not None:
            pass
        try:
            bus.send(can.Message(arbitration_id=0x600 + node, is_extended_id=False, data=data))
        except can.CanError:
            return None     # socketcan: TX queue full because nothing acknowledges (12 V off, wiring)
        end = time.monotonic() + REPLY_TIMEOUT
        while time.monotonic() < end:
            m = bus.recv(timeout=0.02)
            if m is not None and m.arbitration_id == 0x580 + node:
                pos = parse_position(m.data)
                if pos is not None:
                    return pos
        return None


def read(bus, node):
    return send(bus, node, relative_zero())


def turn_offset(pos):
    """The multiple of 360 deg nearest to a reported position.

    After a power cycle a motor can report its position one turn off: on 2026-12-04 yaw was at
    about -10 deg but reported 350 deg (it seems to start in a 0..360 range around its own encoder
    zero). The saved zero is then at 360, not 0, and moving to 0 would turn it almost a full
    circle. Homing goes to the nearest multiple of 360 instead, and joint angles are
    pos - turn_offset(pos)."""
    return 360.0 * round(pos / 360.0)


def joint_angle(pos):
    """Reported position -> angle from the saved zero, in (-180, 180] deg. None stays None."""
    return None if pos is None else pos - turn_offset(pos)


def enable_hold(bus, node):
    """Enable one motor where it already is (target preloaded so it does not jump). Returns deg."""
    name = NAMES[node]
    start = read(bus, node)
    if start is None:
        raise Abort(f'{name}: no reply')
    send(bus, node, absolute(start))
    send(bus, node, CLOSED_LOOP)
    send(bus, node, absolute(start))
    time.sleep(0.3)
    pos = read(bus, node)
    if pos is None or abs(pos - start) > JUMP_DEG:
        raise Abort(f'{name}: moved from {start:.2f} to {pos} deg when enabled')
    return start


def ramp(bus, node, start, target, speed, stop=None):
    """Move an enabled motor from `start` to `target` deg in small absolute steps at `speed` deg/s."""
    name = NAMES[node]
    step = speed * STEP_PERIOD
    cur = start
    while abs(target - cur) > 1e-6:
        if stop is not None and stop.is_set():
            raise Abort(f'{name}: stopped at {cur:.2f} deg')
        cur = min(cur + step, target) if target > cur else max(cur - step, target)
        pos = send(bus, node, absolute(cur))
        if pos is None:
            raise Abort(f'{name}: no reply during the move')
        if abs(pos - cur) > JUMP_DEG:
            raise Abort(f'{name}: at {pos:.2f} deg but target {cur:.2f} deg')
        time.sleep(STEP_PERIOD)


def home(bus, node, speed, log=print, stop=None):
    """Enable one motor and ramp it the short way to its saved zero (the multiple of 360 deg
    nearest to where it is, see turn_offset). `stop` is an optional threading.Event."""
    name = NAMES[node]
    start = read(bus, node)
    if start is None:
        raise Abort(f'{name}: no reply')
    target = turn_offset(start)
    note = f' (reports {start:.2f} = {joint_angle(start):.2f} deg from zero; zero is at {target:.0f})' \
        if target != 0.0 else ''
    log(f'{name:<5} at {joint_angle(start):8.2f} deg -> enable and move to 0 at {speed:.0f} deg/s '
        f'(~{abs(start - target) / speed:.1f} s){note}')
    start = enable_hold(bus, node)
    ramp(bus, node, start, target, speed, stop)
    time.sleep(0.5)
    end = read(bus, node)
    ok = end is not None and abs(end - target) <= TOLERANCE_DEG
    shown = 'no reply' if end is None else f'{joint_angle(end):.2f}'
    log(f'{name:<5} now at {shown} deg  {"OK" if ok else "NOT AT ZERO"}')
    return ok
