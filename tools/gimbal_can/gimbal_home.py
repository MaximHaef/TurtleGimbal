#!/usr/bin/env python3
"""Manual homing of the JC2804 gimbal: enable each motor and move it slowly to its saved zero.

    python3 ~/gimbal_can/gimbal_home.py              # home all three (roll, pitch, yaw)
    python3 ~/gimbal_can/gimbal_home.py --dry-run    # only read positions and print the plan
    python3 ~/gimbal_can/gimbal_home.py --speed 20 --nodes 2

The CAN driver itself (protocol, enable, ramp, home, turn_offset) is in the ROS package:
src/gimbal_control/gimbal_control/jc2804.py. This script is only the command line.

Only commands verified on this hardware are used: closed loop (2B 00 A2 ...) and absolute
position (23 00 23 00 + int32, 0.01 deg). The move is a ramp of small absolute targets, so the
speed is set here and not by the motor's trapezoid parameters. One motor at a time.

Safety:
- Before enabling, the motor's target is set to where it already is, so enabling should not jump.
- Aborts if a motor ends up more than JUMP_DEG away from the target it was just given.
- Ctrl-C stops sending; the motors keep holding the last target. Emergency stop = cut the 12 V.
"""
import argparse

import pkg_path  # noqa: F401  (makes gimbal_control importable)
from gimbal_control import jc2804 as jc


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--speed', type=float, default=30.0, help='deg/s (default 30)')
    p.add_argument('--nodes', type=int, nargs='+', default=[2, 3, 1], choices=[1, 2, 3],
                   help='motor IDs in order (default 2 3 1 = roll, pitch, yaw)')
    p.add_argument('--dry-run', action='store_true', help='only read positions')
    a = p.parse_args()
    if not 1.0 <= a.speed <= 60.0:
        p.error('--speed must be 1..60 deg/s')

    bus = jc.open_bus()
    try:
        if a.dry_run:
            for node in a.nodes:
                pos = jc.read(bus, node)
                plan = ''
                if pos is not None:
                    move = jc.turn_offset(pos) - pos
                    plan = (f'= {jc.joint_angle(pos):.2f} deg from zero; would move {move:+.1f} deg '
                            f'to {jc.turn_offset(pos):.0f} (~{abs(move) / a.speed:.1f} s)')
                print(f'{jc.NAMES[node]:<5} (ID{node}) reports {pos} deg  {plan}')
            return
        results = [jc.home(bus, node, a.speed) for node in a.nodes]
        print('done: all at zero, motors holding.' if all(results) else 'done, but not all at zero.')
    except jc.Abort as e:
        print(f'ABORT: {e}. Motors keep holding their last target; cut 12 V to release.')
    except KeyboardInterrupt:
        print('\nstopped by Ctrl-C. Motors keep holding their last target; cut 12 V to release.')
    finally:
        bus.shutdown()


if __name__ == '__main__':
    main()
