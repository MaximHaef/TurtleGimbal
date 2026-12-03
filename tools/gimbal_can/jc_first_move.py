#!/usr/bin/env python3
"""First motion test of ONE JC motor over CAN: closed loop, relative +5 deg, relative -5 deg.

Only node 1 (yaw) is addressed. Logs every frame from the motor. Stops sending further
commands if the reported position moves more than LIMIT_DEG from the first reading.
There is no CAN 'disable' command known yet: the motor stays in closed loop (holding)
at the end. Emergency stop = cut the 12 V supply.
"""
import struct
import sys
import time

import can

NODE = int(sys.argv[1]) if len(sys.argv) > 1 else 1
LIMIT_DEG = 20.0
bus = can.Bus(interface='slcan', channel='/dev/ttyACM0', bitrate=1000000)
t0 = time.monotonic()
first_pos = None
abort = False


def decode(m):
    d = m.data
    if d[0] == 0x2A:
        pos = int.from_bytes(bytes(d[1:4]), 'big', signed=True) / 100.0     # deg
        vel = struct.unpack('>h', bytes(d[4:6]))[0] / 100.0                 # rpm
        cur = struct.unpack('>h', bytes(d[6:8]))[0] / 100.0                 # A
        return f'status pos {pos:8.2f} deg  vel {vel:7.2f} rpm  cur {cur:6.2f} A', pos
    return 'raw ' + ' '.join(f'{b:02X}' for b in d), None


def listen(seconds, label):
    global first_pos, abort
    end = time.monotonic() + seconds
    n = 0
    last = None
    while time.monotonic() < end:
        m = bus.recv(timeout=0.05)
        if m is None or m.arbitration_id != 0x580 + NODE:
            continue
        text, pos = decode(m)
        n += 1
        if pos is not None:
            if first_pos is None:
                first_pos = pos
            if abs(pos - first_pos) > LIMIT_DEG:
                abort = True
        if n <= 3 or pos is None:
            print(f'  {time.monotonic() - t0:6.2f} s  {label:<10} {text}')
        last = text
    if n > 3:
        print(f'  ... {n} frames, last: {last}')
    if n == 0:
        print(f'  {label}: no frame from the motor')


def send(data, label):
    print(f'{time.monotonic() - t0:6.2f} s  send {label}: ' + ' '.join(f'{b:02X}' for b in data))
    bus.send(can.Message(arbitration_id=0x600 + NODE, is_extended_id=False, data=data))


def rel(deg):
    v = int(round(deg * 100))
    return [0x23, 0x00, 0x25, 0x00] + list(v.to_bytes(4, 'big', signed=True))


try:
    listen(0.5, 'before')
    send([0x2B, 0x00, 0xA2, 0x00, 0x00, 0x01, 0x00, 0x00], 'closed loop')
    listen(2.0, 'closedloop')
    if not abort:
        send(rel(+5.0), 'relative +5 deg')
        listen(2.0, '+5')
    if not abort:
        send(rel(-5.0), 'relative -5 deg')
        listen(2.0, '-5')
    send(rel(0.0), 'relative 0 (read position)')
    listen(0.5, 'end')
    if abort:
        print(f'ABORTED: position moved more than {LIMIT_DEG} deg from {first_pos}')
finally:
    bus.shutdown()
print('done; motor left in closed loop (holding). Cut 12 V to release it.')
