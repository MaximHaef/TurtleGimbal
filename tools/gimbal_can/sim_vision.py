#!/usr/bin/env python3
"""Offline test of IMU stabilisation + AprilTag image feedback (imu_stab.VisionFeedback), no hardware.

Small-angle model at yaw/pitch near zero: camera yaw = base yaw + yaw joint, camera pitch = base
pitch + pitch joint (frame G). What the IMU feedforward cannot see is added on purpose:
- gyro bias on z (drift),
- camera translation: the camera sits off the base's turning centre, so a base yaw shifts the tag
  in the image like an extra camera yaw of TRANSLATION * base yaw (seen at ~1 m on 2026-12-05).
The motors follow their targets with a lag, the camera runs at 15 fps with 0.1 s latency (frame
stamp = grab time, 0.05 s after the exposure). Runs the real imu_stab.stabilize() three times
(IMU only, IMU + image feedback gain 0.2, and gain 0.8 for stability) and compares the tag offset.
"""
import os
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pkg_path  # noqa: E402,F401
from gimbal_control import jc2804 as jc  # noqa: E402
import imu_stab  # noqa: E402

J_MOTOR = np.array([[22.0, 1.2], [3.3, -21.0]])   # px per motor deg, rows dx dy, cols yaw pitch
SIGN = np.array([1.0, -1.0])                       # joint = sign * motor (yaw, pitch)
TAU = {1: 0.06, 2: 0.04, 3: 0.04}                  # s, motor lag (measured 2026-12-04: yaw ~60 ms, pitch ~40 ms)
LATENCY = 0.10                                     # s, image age when detected
GYRO_BIAS_Z = 0.5                                  # deg/s
TRANSLATION = 0.10                                 # image shift per deg of base yaw, as camera deg
RUN = 14.0                                         # s per run (first 4 s not scored)


class World:
    def __init__(self):
        self.t0 = time.monotonic()
        self.cmd = {1: 0.0, 2: 0.0, 3: 0.0}
        self.pos = dict(self.cmd)
        self.hist = []          # (time, camera yaw err, camera pitch err) in camera deg
        self.lock = threading.Lock()
        self.running = True
        threading.Thread(target=self.physics, daemon=True).start()

    def base(self, t):
        """Base yaw and pitch (deg) and their rates (deg/s): hand-like turns and tilts."""
        yaw = 15 * np.sin(2 * np.pi * 0.35 * t) + 5 * np.sin(2 * np.pi * 0.9 * t)
        pit = 6 * np.sin(2 * np.pi * 0.5 * t + 1.0)
        dyaw = 15 * 2 * np.pi * 0.35 * np.cos(2 * np.pi * 0.35 * t) + 5 * 2 * np.pi * 0.9 * np.cos(2 * np.pi * 0.9 * t)
        dpit = 6 * 2 * np.pi * 0.5 * np.cos(2 * np.pi * 0.5 * t + 1.0)
        return yaw, pit, dyaw, dpit

    def physics(self):
        while self.running:
            now = time.monotonic()
            for n in self.pos:
                self.pos[n] += (self.cmd[n] - self.pos[n]) * min(1.0, 0.005 / TAU[n])
            yaw_b, pit_b, _, _ = self.base(now - self.t0)
            cam_yaw = yaw_b + SIGN[0] * self.pos[1] + TRANSLATION * yaw_b
            cam_pit = pit_b + SIGN[1] * self.pos[3]
            with self.lock:
                self.hist.append((now, cam_yaw, cam_pit))
            time.sleep(0.005)

    def send(self, bus, node, data):
        if data[:4] == [0x23, 0x00, 0x23, 0x00]:
            self.cmd[node] = int.from_bytes(bytes(data[4:8]), 'big', signed=True) / 100.0
        return self.pos[node]


class FakeImu:
    def __init__(self, world):
        self.w = world

    def omega_G(self):
        _, _, dyaw, dpit = self.w.base(time.monotonic() - self.w.t0)
        return np.radians([0.0, dpit, dyaw + GYRO_BIAS_Z])


class FakeCam:
    def __init__(self, world):
        self.w, self.seq, self.tag, self.tag_stamp = world, 0, None, 0.0
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        while self.w.running:
            time.sleep(1 / 15)
            now = time.monotonic()
            with self.w.lock:
                old = [h for h in self.w.hist[-200:] if h[0] <= now - LATENCY]
            if not old:
                continue
            _, cy, cp = old[-1]
            e = J_MOTOR @ (SIGN * np.array([cy, cp])) + np.random.normal(0, 1.0, 2)   # camera deg -> motor deg -> px
            self.tag = {'id': 0, 'dx': float(e[0]), 'dy': float(e[1])}
            self.tag_stamp = now - (LATENCY - 0.05)
            self.seq += 1


def run(gain):
    w = World()
    jc.send = w.send
    jc.read = lambda bus, node: w.pos[node]
    cam = FakeCam(w)
    time.sleep(0.3)
    vision = imu_stab.VisionFeedback(cam, J_MOTOR, gain=gain, latency=0.05) if gain else None
    stop = threading.Event()
    th = threading.Thread(target=imu_stab.stabilize, args=(None, FakeImu(w), lambda s: None, stop),
                          kwargs={'axes': ('yaw', 'pitch'), 'vision': vision})
    th.start()
    time.sleep(RUN)
    stop.set()
    th.join()
    w.running = False
    with w.lock:
        h = np.array([x for x in w.hist if x[0] - w.t0 > 4.0])
    err = h[:, 1:]                                         # camera yaw, pitch error (deg)
    px = np.array([J_MOTOR @ (SIGN * e) for e in err])
    yaw_b = np.array([w.base(t - w.t0)[0] for t in h[:, 0]])
    shake = np.sqrt(((px - px.mean(axis=0)) ** 2).sum(axis=1).mean())    # tag moving around (px rms)
    offset = np.hypot(*px.mean(axis=0))                                   # tag away from the centre on average
    return err.std(axis=0), shake, offset, np.std(yaw_b)


def main():
    results = {}
    for gain in (0.0, 0.2, 0.8):
        std, shake, offset, base = run(gain)
        results[gain] = (shake, offset)
        name = 'IMU only' if not gain else f'IMU + image, gain {gain}'
        print(f'{name:24s} camera shake (std) yaw {std[0]:.2f} pitch {std[1]:.2f} deg; tag shake {shake:5.1f} px, '
              f'mean offset from centre {offset:5.1f} px   (base yaw std {base:.1f} deg)')
    assert results[0.2][0] < results[0.0][0], 'image feedback made the shake worse'
    assert results[0.2][1] < 20 and results[0.8][1] < 20, 'image feedback did not centre the tag'
    assert results[0.8][0] < 1.15 * results[0.0][0], 'gain 0.8 unstable'
    print('SIM OK')


if __name__ == '__main__':
    main()
