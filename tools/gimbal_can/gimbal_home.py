#!/usr/bin/env python3
"""Manual homing of the JC2804 gimbal: enable each motor and move it slowly to its saved zero.

    python3 ~/gimbal_can/gimbal_home.py              # home all three (roll, pitch, yaw)
    python3 ~/gimbal_can/gimbal_home.py --dry-run    # only read positions and print the plan
    python3 ~/gimbal_can/gimbal_home.py --speed 20 --nodes 2

Only commands verified on this hardware are used: closed loop (2B 00 A2 ...) and absolute
position (23 00 23 00 + int32, 0.01 deg). The move is a ramp of small absolute targets, so the
speed is set here and not by the motor's trapezoid parameters. One motor at a time.

Safety:
- Before enabling, the motor's target is set to where it already is, so enabling should not jump.
- Aborts if a motor ends up more than JUMP_DEG away from the target it was just given.
- Ctrl-C stops sending; the motors keep holding the last target. Emergency stop = cut the 12 V.
"""
import argparse
import threading
import time

import can

NAMES = {1: 'yaw', 2: 'roll', 3: 'pitch'}
CLOSED_LOOP = [0x2B, 0x00, 0xA2, 0x00, 0x00, 0x01, 0x00, 0x00]
STEP_PERIOD = 0.02          # s between ramp targets
JUMP_DEG = 15.0             # abort if the motor is this far from its target
TOLERANCE_DEG = 1.0         # final position must be within this of zero
BUS_LOCK = threading.Lock()  # one request/reply at a time when several threads share the bus


class Abort(Exception):
    pass


def absolute(deg):
    return [0x23, 0x00, 0x23, 0x00] + list(int(round(deg * 100)).to_bytes(4, 'big', signed=True))


def relative_zero():
    return [0x23, 0x00, 0x25, 0x00, 0, 0, 0, 0]


def send(bus, node, data):
    """Send one command and return the reported position in deg, or None if no reply."""
    with BUS_LOCK:
        while bus.recv(timeout=0) is not None:
            pass
        try:
            bus.send(can.Message(arbitration_id=0x600 + node, is_extended_id=False, data=data))
        except can.CanError:
            return None     # socketcan: TX queue full because nothing acknowledges (12 V off, wiring)
        end = time.monotonic() + 0.2
        while time.monotonic() < end:
            m = bus.recv(timeout=0.02)
            if m is not None and m.arbitration_id == 0x580 + node and m.data[0] == 0x2A:
                return int.from_bytes(bytes(m.data[1:4]), 'big', signed=True) / 100.0
        return None


def read(bus, node):
    return send(bus, node, relative_zero())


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
    """Enable one motor and ramp it to 0 deg. `stop` is an optional threading.Event."""
    name = NAMES[node]
    start = read(bus, node)
    if start is None:
        raise Abort(f'{name}: no reply')
    log(f'{name:<5} at {start:8.2f} deg -> enable and move to 0 at {speed:.0f} deg/s '
        f'(~{abs(start) / speed:.1f} s)')
    start = enable_hold(bus, node)
    ramp(bus, node, start, 0.0, speed, stop)
    time.sleep(0.5)
    end = read(bus, node)
    ok = end is not None and abs(end) <= TOLERANCE_DEG
    log(f'{name:<5} now at {end} deg  {"OK" if ok else "NOT AT ZERO"}')
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--speed', type=float, default=30.0, help='deg/s (default 30)')
    p.add_argument('--nodes', type=int, nargs='+', default=[2, 3, 1], choices=[1, 2, 3],
                   help='motor IDs in order (default 2 3 1 = roll, pitch, yaw)')
    p.add_argument('--dry-run', action='store_true', help='only read positions')
    a = p.parse_args()
    if not 1.0 <= a.speed <= 60.0:
        p.error('--speed must be 1..60 deg/s')

    bus = can.Bus(interface='socketcan', channel='can0')
    try:
        if a.dry_run:
            for node in a.nodes:
                pos = read(bus, node)
                plan = f'would move {abs(pos):.1f} deg (~{abs(pos) / a.speed:.1f} s)' if pos is not None else ''
                print(f'{NAMES[node]:<5} (ID{node}) at {pos} deg  {plan}')
            return
        results = [home(bus, node, a.speed) for node in a.nodes]
        print('done: all at zero, motors holding.' if all(results) else 'done, but not all at zero.')
    except Abort as e:
        print(f'ABORT: {e}. Motors keep holding their last target; cut 12 V to release.')
    except KeyboardInterrupt:
        print('\nstopped by Ctrl-C. Motors keep holding their last target; cut 12 V to release.')
    finally:
        bus.shutdown()


if __name__ == '__main__':
    main()
