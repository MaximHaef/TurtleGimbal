#!/usr/bin/env python3
"""Offline AprilTag detection on the frames recorded by cam_record.py (run on the laptop).

    python tags_from_frames.py <run_dir> [<run_dir> ...]

Reads <run_dir>/cam/frames.mjpg + frames.csv, writes <run_dir>/tags.csv with one row per frame:
t_wall, t_mono, found, id, cx, cy, dx, dy, side, angle, x0..y3 (same columns as tag_logger.py).
dx + = right, dy + = up, px from the image centre; full resolution, sub-pixel corners.
"""
import math
import sys
from pathlib import Path

import cv2
import numpy as np


def make_detector():
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    if hasattr(cv2.aruco, 'ArucoDetector'):
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        det = cv2.aruco.ArucoDetector(d, p)
        return lambda g: det.detectMarkers(g)
    p = cv2.aruco.DetectorParameters_create()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return lambda g: cv2.aruco.detectMarkers(g, d, parameters=p)


def run(rd):
    rd = Path(rd)
    idx = np.genfromtxt(rd / 'cam' / 'frames.csv', delimiter=',', names=True)
    detect = make_detector()
    n = found = 0
    with open(rd / 'cam' / 'frames.mjpg', 'rb') as fm, open(rd / 'tags.csv', 'w') as out:
        out.write('t_wall,t_mono,found,id,cx,cy,dx,dy,side,angle,x0,y0,x1,y1,x2,y2,x3,y3\n')
        for r in np.atleast_1d(idx):
            fm.seek(int(r['offset']))
            g = cv2.imdecode(np.frombuffer(fm.read(int(r['size'])), np.uint8), cv2.IMREAD_GRAYSCALE)
            n += 1
            if g is None:
                continue
            h, w = g.shape
            corners, ids, _ = detect(g)
            if ids is None:
                out.write(f"{r['t_wall']:.4f},{r['t_mono']:.4f},0" + ',' * 15 + '\n')
                continue
            best = max(zip(corners, ids.ravel()),
                       key=lambda ci: np.mean([np.linalg.norm(ci[0].reshape(4, 2)[k] - ci[0].reshape(4, 2)[(k + 1) % 4]) for k in range(4)]))
            pts = best[0].reshape(4, 2)
            side = float(np.mean([np.linalg.norm(pts[k] - pts[(k + 1) % 4]) for k in range(4)]))
            cx, cy = pts.mean(axis=0)
            ang = math.degrees(math.atan2(pts[1][1] - pts[0][1], pts[1][0] - pts[0][0]))
            found += 1
            out.write(f"{r['t_wall']:.4f},{r['t_mono']:.4f},1,{int(best[1])},{cx:.2f},{cy:.2f},"
                      f"{cx - w / 2:.2f},{h / 2 - cy:.2f},{side:.2f},{ang:.2f},"
                      + ','.join(f'{v:.2f}' for v in pts.ravel()) + '\n')
    print(f'{rd.name}: {n} frames, tag in {found} ({100.0 * found / max(n, 1):.0f} %)')


if __name__ == '__main__':
    for a in sys.argv[1:]:
        run(a)
