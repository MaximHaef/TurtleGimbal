#!/usr/bin/env python3
"""Enable ONE motor where it is (no move), poll its replies for a few seconds, report jitter.

    python3 ~/exp/holdcheck.py <node 1|2|3> [seconds]

Only enable_hold (target = current position) and status reads; no move. The motor keeps
holding afterwards; cut 12 V to release.
"""
import sys
import time

sys.path.insert(0, '/home/user/TurtleGimbal/src/gimbal_control')
import numpy as np
from gimbal_control import jc2804 as jc

node = int(sys.argv[1])
secs = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
bus = jc.open_bus()
raw = []


def status():
    with jc.BUS_LOCK:
        while bus.recv(timeout=0) is not None:
            pass
        bus.send(jc.can.Message(arbitration_id=0x600 + node, is_extended_id=False, data=jc.relative_zero()))
        end = time.monotonic() + jc.REPLY_TIMEOUT
        while time.monotonic() < end:
            m = bus.recv(timeout=0.02)
            if m is not None and m.arbitration_id == 0x580 + node and m.data[0] == 0x2A:
                return bytes(m.data)
    return None


before = [status() for _ in range(10)]
print(f'{jc.NAMES[node]} (ID{node}) limp, last reply: {before[-1].hex(" ") if before[-1] else None}')
start = jc.enable_hold(bus, node)
print(f'enabled, holding at {start:.2f} deg')
t0 = time.monotonic()
while time.monotonic() - t0 < secs:
    d = status()
    if d:
        raw.append(d)
    time.sleep(0.01)
pos = np.array([int.from_bytes(d[1:4], 'big', signed=True) / 100 for d in raw])
b5 = np.array([int.from_bytes(d[4:6], 'big', signed=True) for d in raw])
b7 = np.array([int.from_bytes(d[6:8], 'big', signed=True) for d in raw])
print(f'{len(raw)} replies in {secs:.1f} s')
print(f'position  mean {pos.mean():.2f}  std {pos.std():.3f}  min {pos.min():.2f}  max {pos.max():.2f} deg')
print(f'bytes4-5  mean {b5.mean():.1f}  std {b5.std():.1f}  min {b5.min()}  max {b5.max()}  (velocity?)')
print(f'bytes6-7  mean {b7.mean():.1f}  std {b7.std():.1f}  min {b7.min()}  max {b7.max()}  (current?)')
print('last 5 raw:', ' | '.join(d.hex(' ') for d in raw[-5:]))
print('motor keeps holding; cut 12 V to release')
