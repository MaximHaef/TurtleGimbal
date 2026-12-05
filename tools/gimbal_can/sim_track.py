#!/usr/bin/env python3
"""Offline test of tag_track with a simulated bus and camera (no CAN, no motion).

Closer to the real gimbal than the first version:
- the camera image is 0.1 s old when the detector gets it (driver/USB latency),
- the motors follow their target with a lag, pitch much slower than yaw (a soft axis, like the
  real pitch that did not reach +5 deg in 0.8 s),
- camera mounted so that yaw moves the tag left/right and pitch up/down (as calibrated on 2026-12-03).
Checks that calibrate() recovers J from the encoder, that track() settles without oscillating,
and that it moves smoothly: the yaw target changes every LOOP by at most MAX_RATE * LOOP, without
the stop-and-go of the first version (target jumped once per frame, then waited).
The frame time stamp is the grab time, 0.06 s after the exposure here (track assumes 0.05 s).
"""
import collections
import os
import sys
import tempfile
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pkg_path  # noqa: E402,F401  (makes gimbal_control importable)
from gimbal_control import jc2804 as gh  # noqa: E402
import tag_track          # noqa: E402

J_TRUE = np.array([[22.0, 1.2], [3.3, -21.0]])     # px/deg, rows dx dy, cols yaw pitch
TAU = {1: 0.05, 2: 0.05, 3: 0.4}                     # s, motor lag (pitch soft)
LATENCY = 0.10                                       # s, image age when read
cmd = {1: 0.0, 2: 0.0, 3: 0.0}
pos = dict(cmd)
target_angle = np.array([1.0, -0.5])
history = collections.deque(maxlen=200)
cmd_log = []                                         # (time, yaw target) at every send


def physics():
    while True:
        for n in pos:
            pos[n] += (cmd[n] - pos[n]) * min(1.0, 0.005 / TAU[n])
        history.append((time.monotonic(), pos[1], pos[3]))
        time.sleep(0.005)


def fake_send(bus, node, data):
    if data[:4] == [0x23, 0x00, 0x23, 0x00]:
        cmd[node] = int.from_bytes(bytes(data[4:8]), 'big', signed=True) / 100.0
        if node == 1:
            cmd_log.append((time.monotonic(), cmd[1]))
    return pos[node]


gh.send = fake_send
gh.read = lambda bus, node: pos[node]
tag_track.CALIB_FILE = os.path.join(tempfile.mkdtemp(), 'calib.json')


class FakeCam:
    def __init__(self):
        self.seq, self.tag, self.tag_stamp = 0, None, 0.0
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        while True:
            time.sleep(1 / 15)
            now = time.monotonic()
            old = [h for h in history if h[0] <= now - LATENCY]
            if not old:
                continue
            _, yaw, pitch = old[-1]
            e = J_TRUE @ (np.array([yaw, pitch]) - target_angle) + np.random.normal(0, 1.0, 2)
            self.tag = None if abs(e[0]) > 480 or abs(e[1]) > 270 else {'id': 0, 'dx': e[0], 'dy': e[1]}
            self.tag_stamp = now - (LATENCY - 0.06)    # grab time: 0.06 s after the exposure
            self.seq += 1


threading.Thread(target=physics, daemon=True).start()
cam = FakeCam()
time.sleep(0.5)
stop = threading.Event()
log = lambda s: print('  ' + s)
print('calibrate:')
tag_track.calibrate(None, cam, log, stop)
J = tag_track.load_calibration()
print('J measured', J.round(1).tolist(), 'true', J_TRUE.tolist())
assert np.allclose(J, J_TRUE, rtol=0.15, atol=1.5), 'calibration wrong'

print('track:')
target_angle[:] = [10.0, -6.0]
t_step = time.monotonic()
th = threading.Thread(target=tag_track.track, args=(None, cam, log, stop), kwargs={'gain': 0.4})
th.start()
errs = []
t0 = time.monotonic()
while time.monotonic() - t0 < 5:
    if cam.tag:
        errs.append((time.monotonic() - t0, np.hypot(cam.tag['dx'], cam.tag['dy'])))
    time.sleep(0.05)
late = [e for t, e in errs if t > 3]
after = [(t, c) for t, c in cmd_log if t > t_step]
t_move = next(t for (t, c), (_, c0) in zip(after[1:], after) if abs(c - c0) > 1e-3)   # tracking started
moving = [(t, c) for t, c in after if t_move <= t < t_move + 0.6]   # yaw still far from 10 deg
inc = np.abs(np.diff([c for t, c in moving]))
still = np.mean(inc < 1e-3)
print(f'  smoothness while moving: {len(inc)} sends, largest step {inc.max():.2f} deg '
      f'(limit {tag_track.MAX_RATE * tag_track.LOOP:.2f}), unchanged in {100 * still:.0f} % of them')
print(f'  step 10/6 deg: error 1 s after start {[round(e) for t, e in errs if 0.9 < t - (t_move - t0) < 1.1][:1]} px, '
      f'3-5 s max {max(late):.1f} px, yaw {pos[1]:.2f} pitch {pos[3]:.2f}')
for k in range(40):                                  # tag moving at 10 deg/s in yaw
    target_angle[0] += 0.5
    time.sleep(0.05)
time.sleep(3)
err2 = np.hypot(cam.tag['dx'], cam.tag['dy'])
print(f'  after moving tag: yaw {pos[1]:.2f} (tag {target_angle[0]:.1f}), error {err2:.1f} px')
stop.set()
th.join()
assert max(late) < 25 and err2 < 25
assert inc.max() <= tag_track.MAX_RATE * tag_track.LOOP * 1.01 + 0.011 and still < 0.1, 'not smooth'
print('SIM OK')
