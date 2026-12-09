#!/usr/bin/env python3
"""Record the raw MJPEG frames of the gimbal camera with timestamps; no decoding, no detection
(about 1 % CPU, so it does not slow the control loop or the predictor). Never touches CAN.

    python3 cam_record.py <out_dir>      # until SIGINT / SIGTERM

Writes <out_dir>/frames.mjpg (the JPEG frames back to back) and <out_dir>/frames.csv:
  i, t_wall (time.time() right after the frame was read, gimbal Pi clock = ROS stamps),
  t_mono, offset, size (bytes in frames.mjpg).
The AprilTag is found offline on the laptop (tags_from_frames.py). The USB camera adds its own
latency (about 0.05-0.1 s) before t_wall; it is the same in every run.
"""
import os
import signal
import sys
import threading
import time

import cv2


def find_camera():
    by_id = '/dev/v4l/by-id'
    if os.path.isdir(by_id):
        for name in sorted(os.listdir(by_id)):
            if 'DECXIN' in name and name.endswith('video-index0'):
                return os.path.realpath(os.path.join(by_id, name))
    return 0


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    stop = threading.Event()
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, lambda *_: stop.set())
    cap = cv2.VideoCapture(find_camera(), cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)       # raw MJPEG bytes, no decoding
    if not cap.isOpened():
        print('cannot open camera', flush=True)
        os._exit(1)
    fm = open(os.path.join(out, 'frames.mjpg'), 'wb', buffering=4 << 20)
    fc = open(os.path.join(out, 'frames.csv'), 'w')
    fc.write('i,t_wall,t_mono,offset,size\n')
    i = off = 0
    while not stop.is_set():
        ok, f = cap.read()
        tw, tm = time.time(), time.monotonic()
        if not ok or f is None:
            time.sleep(0.01)
            continue
        b = f.tobytes()
        fm.write(b)
        fc.write(f'{i},{tw:.4f},{tm:.4f},{off},{len(b)}\n')
        off += len(b)
        i += 1
    fm.close()
    fc.close()
    print(f'{i} frames, {off / 1e6:.0f} MB', flush=True)
    cap.release()
    os._exit(0)


if __name__ == '__main__':
    main()
