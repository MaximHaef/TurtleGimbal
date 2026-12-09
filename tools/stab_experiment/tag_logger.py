#!/usr/bin/env python3
"""Camera-only AprilTag logger for the stabilisation experiment. Never touches CAN or the IMU.

    python3 tag_logger.py --check              # print the tag offset for 10 s (place the tag)
    python3 tag_logger.py out.csv [--fps 15]   # log until Ctrl-C / SIGINT / SIGTERM

One row per processed frame:
  t_wall   time.time() when the frame was grabbed (gimbal Pi clock, same clock as ROS stamps)
  t_mono   time.monotonic() of the same moment
  found    1 if a tag36h11 tag was found, else 0
  id, cx, cy, dx, dy, side, angle, x0..y3
  dx + = right, dy + = up (px from the image centre, as on the gimbal_web page); angle = deg of
  the tag's top edge (x0,y0)->(x1,y1) in the image, for roll; side = mean edge length in px.
The camera grab time is not the exposure time: the USB camera adds about 0.05-0.1 s (gimbal_can
README). The same latency applies to every run, so it does not bias the A/B comparison.
"""
import argparse
import math
import os
import signal
import sys
import threading
import time

import cv2
import numpy as np

W, H = 1280, 720


def find_camera():
    by_id = '/dev/v4l/by-id'
    if os.path.isdir(by_id):
        for name in sorted(os.listdir(by_id)):
            if 'DECXIN' in name and name.endswith('video-index0'):
                return os.path.realpath(os.path.join(by_id, name))
    return 0


class Grabber:
    """Grab every frame (cheap) and decode only the newest one when asked."""

    def __init__(self, device):
        self.cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            sys.exit(f'cannot open camera {device}')
        self.want, self.ready = threading.Event(), threading.Event()
        self.latest = None
        self.stop = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def close(self):
        self.stop = True
        self.thread.join(timeout=2.0)
        self.cap.release()

    def _run(self):
        while not self.stop:
            if not self.cap.grab():
                time.sleep(0.05)
                continue
            tw, tm = time.time(), time.monotonic()
            if self.want.is_set():
                ok, frame = self.cap.retrieve()
                if ok:
                    self.latest = (frame, tw, tm)
                    self.want.clear()
                    self.ready.set()

    def frame(self, timeout=1.0):
        self.ready.clear()
        self.want.set()
        return self.latest if self.ready.wait(timeout) else None


def detector():
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    p = cv2.aruco.DetectorParameters_create()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return d, p


def detect(frame, d, p, scale):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1 else gray
    corners, ids, _ = cv2.aruco.detectMarkers(small, d, parameters=p)
    if ids is None:
        return None
    best = None
    for c, i in zip(corners, ids.ravel()):
        pts = c.reshape(4, 2) / scale
        side = float(np.mean([np.linalg.norm(pts[k] - pts[(k + 1) % 4]) for k in range(4)]))
        if best is None or side > best[2]:
            best = (int(i), pts, side)
    if scale != 1:   # refine the corners on the full image
        pts = best[1].astype(np.float32).reshape(-1, 1, 2)
        cv2.cornerSubPix(gray, pts, (5, 5), (-1, -1),
                         (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.01))
        best = (best[0], pts.reshape(4, 2), best[2])
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out', nargs='?')
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--fps', type=float, default=15.0)
    ap.add_argument('--scale', type=float, default=0.5, help='detect on a smaller image (CPU)')
    a = ap.parse_args()
    if not a.check and not a.out:
        ap.error('give an output CSV or --check')

    stop = threading.Event()
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, lambda *_: stop.set())
    g = Grabber(find_camera())
    d, p = detector()
    f = None
    if a.out:
        f = open(a.out, 'w')
        f.write('t_wall,t_mono,found,id,cx,cy,dx,dy,side,angle,x0,y0,x1,y1,x2,y2,x3,y3\n')
    t_end = time.monotonic() + 10.0 if a.check else float('inf')
    n = found = 0
    next_at = time.monotonic()
    while not stop.is_set() and time.monotonic() < t_end:
        wait = next_at - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        next_at = max(next_at + 1.0 / a.fps, time.monotonic())
        got = g.frame()
        if got is None:
            continue
        frame, tw, tm = got
        h, w = frame.shape[:2]
        r = detect(frame, d, p, a.scale)
        n += 1
        if r is None:
            row = f'{tw:.4f},{tm:.4f},0' + ',' * 15
            if a.check:
                print('no tag')
        else:
            found += 1
            i, pts, side = r
            cx, cy = pts.mean(axis=0)
            dx, dy = cx - w / 2.0, h / 2.0 - cy
            ang = math.degrees(math.atan2(pts[1][1] - pts[0][1], pts[1][0] - pts[0][0]))
            row = (f'{tw:.4f},{tm:.4f},1,{i},{cx:.2f},{cy:.2f},{dx:.2f},{dy:.2f},{side:.2f},{ang:.2f},'
                   + ','.join(f'{v:.2f}' for v in pts.ravel()))
            if a.check:
                print(f'tag {i}: dx {dx:+6.0f}  dy {dy:+6.0f} px   size {side:4.0f} px   angle {ang:+6.1f} deg')
        if f:
            f.write(row + '\n')
    if f:
        f.close()
    print(f'{n} frames, tag found in {found} ({100.0 * found / max(n, 1):.0f} %)', flush=True)
    g.close()
    os._exit(0)     # OpenCV's capture thread can abort at interpreter exit; the CSV is closed already


if __name__ == '__main__':
    main()
