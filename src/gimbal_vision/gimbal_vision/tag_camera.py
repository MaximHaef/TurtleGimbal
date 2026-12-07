"""Camera reading and AprilTag detection for the vision node, without ROS.

Ported from tools/gimbal_can/gimbal_web.py (TagCamera, find_camera), which ran on the gimbal Pi with
the IMU + image feedback on 2026-12-05:

- `FrameGrabber`: a reader thread takes every frame off the camera queue without decoding it
  (grab) and decodes only the frame that is asked for (retrieve). Decoding frames that are thrown
  away costs CPU; leaving them in the driver queue made the detector see old frames. A camera that
  stops delivering for `reopen_after` s is opened again (the USB camera can re-enumerate).
- `TagDetector`: tag36h11 search on a downscaled grey image (`detect_scale`, much less CPU),
  corners reported in full-size pixels.
- `largest_tag`: the tag with the largest side, its offset from the image centre
  (dx + = right, dy + = up on the screen, as in gimbal_web and the tracking calibration).
"""
import os
import threading
import time

import cv2
import numpy as np

ROTATIONS = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def find_camera(name_hint):
    """The USB camera by name in /dev/v4l/by-id (a re-plug can renumber /dev/videoN); 0 if not found."""
    by_id = '/dev/v4l/by-id'
    if name_hint and os.path.isdir(by_id):
        for name in sorted(os.listdir(by_id)):
            if name_hint in name and name.endswith('video-index0'):
                return os.path.realpath(os.path.join(by_id, name))
    return 0


def open_capture(device, width, height, fps):
    """V4L2 capture in MJPG at the given size and rate (the camera's 1280x720 at 30 fps by default)."""
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


class FrameGrabber:
    """Reader thread over a capture. next_frame() returns (frame, grab_stamp) of the next frame
    grabbed after the call, or None after `timeout`. `clock()` gives the stamp (any number)."""

    def __init__(self, open_fn, clock, reopen_after=2.0, log=print):
        self.open_fn, self.clock, self.reopen_after, self.log = open_fn, clock, reopen_after, log
        self.cap = open_fn()
        self.latest = None
        self.want = threading.Event()
        self.ready = threading.Event()
        self.stop_event = threading.Event()
        self.reopens = 0
        self.thread = threading.Thread(target=self._reader, name='camera_reader', daemon=True)
        self.thread.start()

    def _reader(self):
        last_frame = time.monotonic()
        while not self.stop_event.is_set():
            if not self.cap.grab():
                if time.monotonic() - last_frame > self.reopen_after:
                    self.log('camera lost: opening it again')
                    self.cap.release()
                    self.cap = self.open_fn()
                    self.reopens += 1
                    last_frame = time.monotonic()
                self.stop_event.wait(0.2)
                continue
            last_frame = time.monotonic()
            stamp = self.clock()
            if self.want.is_set():
                ok, frame = self.cap.retrieve()
                if ok:
                    self.latest = (frame, stamp)
                    self.want.clear()
                    self.ready.set()

    def next_frame(self, timeout=1.0):
        self.ready.clear()
        self.want.set()
        if not self.ready.wait(timeout):
            return None
        return self.latest

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=1.0)
        self.cap.release()


class TagDetector:
    """AprilTag tag36h11 detection (OpenCV aruco, 4.5 and 4.7+ API)."""

    def __init__(self, detect_scale=0.5):
        if not 0.1 <= detect_scale <= 1.0:
            raise ValueError('detect_scale must be in [0.1, 1]')
        self.scale = detect_scale
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        if hasattr(cv2.aruco, 'ArucoDetector'):             # OpenCV >= 4.7
            detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
            self._detect = detector.detectMarkers
        else:                                                # OpenCV 4.5 (Ubuntu 22.04, the gimbal Pi)
            params = cv2.aruco.DetectorParameters_create()
            self._detect = lambda img: cv2.aruco.detectMarkers(img, dictionary, parameters=params)

    def detect(self, frame):
        """[(id, corners (4, 2) in full-size px)] in a BGR or grey frame."""
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.scale != 1.0:
            gray = cv2.resize(gray, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        corners, ids, _ = self._detect(gray)
        if ids is None:
            return []
        return [(int(i), c.reshape(4, 2) / self.scale) for c, i in zip(corners, ids.ravel())]


def largest_tag(detections, width, height, tag_id=-1):
    """The largest detected tag (only `tag_id` if >= 0) as a dict, or None."""
    best = None
    for i, pts in detections:
        if tag_id >= 0 and i != tag_id:
            continue
        side = float(np.mean([np.linalg.norm(pts[k] - pts[(k + 1) % 4]) for k in range(4)]))
        if best is None or side > best['side']:
            cx, cy = pts.mean(axis=0)
            best = {'id': i, 'cx': float(cx), 'cy': float(cy), 'dx': float(cx - width / 2.0),
                    'dy': float(height / 2.0 - cy), 'side': side, 'corners': pts}
    return best


def annotate(frame, tag, text):
    """Draw the tag, the line from the image centre to it and a status text (for the debug image)."""
    h, w = frame.shape[:2]
    if tag is not None:
        cv2.polylines(frame, [tag['corners'].astype(np.int32)], True, (0, 255, 255), 2)
        cv2.line(frame, (w // 2, h // 2), (int(tag['cx']), int(tag['cy'])), (0, 0, 255), 2)
        text += f'  dx {tag["dx"]:+.0f} dy {tag["dy"]:+.0f} px'
    cv2.drawMarker(frame, (w // 2, h // 2), (0, 255, 0), cv2.MARKER_CROSS, 30, 2)
    cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    return frame
