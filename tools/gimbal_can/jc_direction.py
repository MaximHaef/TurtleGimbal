#!/usr/bin/env python3
"""Direction test: each motor in turn (yaw 1, roll 2, pitch 3) +30 deg, hold 3 s, -30 deg back.

One motor at a time, 10 s per motor. Prints the reported positions. Stops if a reported
position is more than 45 deg away from that motor's start.
"""
import struct
import time

import can

STEP = 30.0
LIMIT = 45.0
NAMES = {1: 'yaw', 2: 'roll', 3: 'pitch'}
bus = can.Bus(interface='slcan', channel='/dev/ttyACM0', bitrate=1000000)
t0 = time.monotonic()


def cmd(node, data):
    bus.send(can.Message(arbitration_id=0x600 + node, is_extended_id=False, data=data))
    end = time.monotonic() + 0.3
    while time.monotonic() < end:
        m = bus.recv(timeout=0.05)
        if m is not None and m.arbitration_id == 0x580 + node and m.data[0] == 0x2A:
            return int.from_bytes(bytes(m.data[1:4]), 'big', signed=True) / 100.0
    return None


def rel(deg):
    return [0x23, 0x00, 0x25, 0x00] + list(int(round(deg * 100)).to_bytes(4, 'big', signed=True))


def wait_until(t):
    while time.monotonic() - t0 < t:
        time.sleep(0.01)


try:
    for k, node in enumerate((1, 2, 3)):
        base = 10.0 * k
        wait_until(base)
        start = cmd(node, [0x2B, 0x00, 0xA2, 0x00, 0x00, 0x01, 0x00, 0x00])   # closed loop (already on)
        print(f'{time.monotonic() - t0:5.1f} s  {NAMES[node]:<5} start {start} deg -> +{STEP:.0f} deg')
        cmd(node, rel(+STEP))
        wait_until(base + 3.0)
        held = cmd(node, rel(0.0))
        print(f'{time.monotonic() - t0:5.1f} s  {NAMES[node]:<5} holding at {held} deg -> back')
        if start is not None and held is not None and abs(held - start) > LIMIT:
            print('ABORT: moved too far'); break
        cmd(node, rel(-STEP))
        wait_until(base + 5.0)
        end = cmd(node, rel(0.0))
        print(f'{time.monotonic() - t0:5.1f} s  {NAMES[node]:<5} back at {end} deg')
finally:
    bus.shutdown()
print('done; all motors stay in closed loop (holding).')
