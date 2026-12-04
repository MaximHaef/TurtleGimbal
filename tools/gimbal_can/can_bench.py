#!/usr/bin/env python3
"""Read-only CAN check of the JC motors: 'read bus voltage' (4B 00 04 00 ...) to IDs 1-3, N times.

Never sends closed-loop, position or speed commands: the motors do not move.
Prints per-ID reply count, voltage and request->reply round-trip time.

    python3 can_bench.py slcan /dev/ttyACM0 [N]
    python3 can_bench.py socketcan can0 [N]
"""
import statistics
import sys
import time

import can

iface, channel = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 100
kw = {'bitrate': 1000000} if iface == 'slcan' else {}
bus = can.Bus(interface=iface, channel=channel, **kw)
READ_VOLT = [0x4B, 0x00, 0x04, 0x00, 0, 0, 0, 0]
try:
    while bus.recv(timeout=0.05) is not None:
        pass
    for node in (1, 2, 3):
        rtt, volts, missing, other, late = [], set(), 0, 0, {}
        for _ in range(n):
            t = time.perf_counter()
            bus.send(can.Message(arbitration_id=0x600 + node, is_extended_id=False, data=READ_VOLT))
            end, got = t + 0.2, False
            while time.perf_counter() < end:
                m = bus.recv(timeout=0.02)
                if m is None:
                    continue
                if m.arbitration_id == 0x580 + node and m.data[0] == 0x4B and m.data[2] == 0x04:
                    rtt.append((time.perf_counter() - t) * 1e3)
                    volts.add(((m.data[4] << 8) | m.data[5]) / 10)
                    got = True
                    break
                other += 1
                late[hex(m.arbitration_id)] = late.get(hex(m.arbitration_id), 0) + 1
            missing += not got
            time.sleep(0.002)
        if rtt:
            q = statistics.quantiles(rtt, n=100)
            print(f'ID{node}: {len(rtt)}/{n} replies, voltage {sorted(volts)} V, round trip ms: '
                  f'median {statistics.median(rtt):.2f}  p95 {q[94]:.2f}  max {max(rtt):.2f}'
                  f'  (other frames {other} {late})')
        else:
            print(f'ID{node}: 0/{n} replies (other frames {other})')
finally:
    bus.shutdown()
