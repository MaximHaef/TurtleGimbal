#!/usr/bin/env python3
"""Read-only: ask each JC motor (1 yaw, 2 roll, 3 pitch) for its status with 'relative 0 deg'.

Does not send the closed-loop command and commands no motion.
"""
import struct
import time

import can

NAMES = {1: 'yaw', 2: 'roll', 3: 'pitch'}
bus = can.Bus(interface='slcan', channel='/dev/ttyACM0', bitrate=1000000)
try:
    while bus.recv(timeout=0.05) is not None:
        pass
    for node in (1, 2, 3):
        bus.send(can.Message(arbitration_id=0x600 + node, is_extended_id=False,
                             data=[0x23, 0x00, 0x25, 0x00, 0, 0, 0, 0]))
        end, reply = time.monotonic() + 0.3, None
        while time.monotonic() < end:
            m = bus.recv(timeout=0.05)
            if m is not None and m.arbitration_id == 0x580 + node and m.data[0] == 0x2A:
                reply = m
                break
        if reply is None:
            print(f'{NAMES[node]:<5} (ID{node}): no reply')
            continue
        d = bytes(reply.data)
        pos = int.from_bytes(d[1:4], 'big', signed=True) / 100.0
        vel = struct.unpack('>h', d[4:6])[0] / 100.0
        cur = struct.unpack('>h', d[6:8])[0] / 100.0
        print(f'{NAMES[node]:<5} (ID{node}): pos {pos:8.2f} deg  vel {vel:6.2f} rpm  cur {cur:6.2f} A')
finally:
    bus.shutdown()
