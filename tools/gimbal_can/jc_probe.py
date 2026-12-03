#!/usr/bin/env python3
"""Read-only probe of JC smart motors over CANable (slcan, /dev/ttyACM0, 1 Mbit/s).

1. listen 2 s without sending anything
2. for node IDs 1..8: send 'read bus voltage' (4B 00 04 00 ...) to 0x600+id and wait for 0x580+id
Never sends closed-loop, position or speed commands: the motors do not move.
"""
import sys
import time

import can

CHANNEL = sys.argv[1] if len(sys.argv) > 1 else '/dev/ttyACM0'
bus = can.Bus(interface='slcan', channel=CHANNEL, bitrate=1000000)


def fmt(m):
    return f'id 0x{m.arbitration_id:03X} [{m.dlc}] ' + ' '.join(f'{b:02X}' for b in m.data)


try:
    print('== listening 2 s (nothing sent)')
    end = time.monotonic() + 2.0
    seen = 0
    while time.monotonic() < end:
        m = bus.recv(timeout=0.1)
        if m is not None:
            seen += 1
            if seen <= 10:
                print('  ', fmt(m))
    print(f'   {seen} frames received')

    print('== read bus voltage from node IDs 1..8')
    for node in range(1, 9):
        bus.send(can.Message(arbitration_id=0x600 + node, is_extended_id=False,
                             data=[0x4B, 0x00, 0x04, 0, 0, 0, 0, 0]))
        end = time.monotonic() + 0.3
        answer = None
        while time.monotonic() < end:
            m = bus.recv(timeout=0.05)
            if m is not None and m.arbitration_id == 0x580 + node:
                answer = m
                break
            if m is not None:
                print(f'   (other frame while waiting for node {node}: {fmt(m)})')
        if answer is None:
            print(f'   node {node}: no answer')
        else:
            d = answer.data
            volt = ((d[4] << 8) | d[5]) / 10 if d[0] == 0x4B and d[2] == 0x04 else None
            print(f'   node {node}: {fmt(answer)}' + (f'  -> {volt:.1f} V' if volt is not None else ''))
finally:
    bus.shutdown()
