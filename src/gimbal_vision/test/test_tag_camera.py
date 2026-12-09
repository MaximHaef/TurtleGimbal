import time

import cv2
import numpy as np
import pytest

from gimbal_vision.tag_camera import FrameGrabber, TagDetector, largest_tag

W, H = 960, 540


def marker(tag_id, side):
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    if hasattr(cv2.aruco, 'generateImageMarker'):
        return cv2.aruco.generateImageMarker(d, tag_id, side)
    return cv2.aruco.drawMarker(d, tag_id, side)


def scene(tags):
    """White 960x540 BGR image with tags [(id, side, centre x, centre y)]."""
    img = np.full((H, W), 255, np.uint8)
    for tag_id, side, cx, cy in tags:
        x0, y0 = int(cx - side / 2), int(cy - side / 2)
        img[y0:y0 + side, x0:x0 + side] = marker(tag_id, side)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


@pytest.mark.parametrize('scale', [1.0, 0.5])
def test_offset_from_the_image_centre_right_and_up_positive(scale):
    img = scene([(0, 120, W / 2 + 100, H / 2 - 50)])        # right of and above the centre
    tag = largest_tag(TagDetector(scale).detect(img), W, H)
    assert tag['id'] == 0
    assert tag['dx'] == pytest.approx(100, abs=2.0)
    assert tag['dy'] == pytest.approx(50, abs=2.0)
    assert tag['side'] == pytest.approx(120, abs=4.0)


def test_largest_tag_and_id_filter():
    img = scene([(0, 80, 200, 200), (3, 140, 700, 300)])
    dets = TagDetector(0.5).detect(img)
    assert sorted(i for i, _ in dets) == [0, 3]
    assert largest_tag(dets, W, H)['id'] == 3
    assert largest_tag(dets, W, H, tag_id=0)['id'] == 0
    assert largest_tag(dets, W, H, tag_id=5) is None


def test_no_tag():
    assert largest_tag(TagDetector(0.5).detect(scene([])), W, H) is None


class FakeCapture:
    """grab() succeeds `frames` times, then fails (camera lost)."""

    def __init__(self, frames=10**9):
        self.n, self.frames, self.released = 0, frames, False

    def grab(self):
        time.sleep(0.002)
        if self.n >= self.frames:
            return False
        self.n += 1
        return True

    def retrieve(self):
        return True, np.full((4, 4, 3), self.n, np.uint8)

    def release(self):
        self.released = True


def test_grabber_returns_a_frame_grabbed_after_the_request():
    caps = [FakeCapture()]
    g = FrameGrabber(lambda: caps[-1], clock=time.monotonic)
    try:
        t = time.monotonic()
        frame, stamp = g.next_frame(timeout=1.0)
        assert stamp >= t and frame.shape == (4, 4, 3)
    finally:
        g.stop()


def test_grabber_reopens_a_lost_camera():
    caps = []

    def open_fn():
        caps.append(FakeCapture(frames=3 if not caps else 10**9))
        return caps[-1]

    g = FrameGrabber(open_fn, clock=time.monotonic, reopen_after=0.1, log=lambda s: None)
    try:
        end = time.monotonic() + 2.0
        while g.reopens == 0 and time.monotonic() < end:
            time.sleep(0.02)
        assert g.reopens == 1 and caps[0].released
        assert g.next_frame(timeout=1.0) is not None
    finally:
        g.stop()
