"""Vision node (ARCHITECTURE.md 4.4; Paper_changes.md §12): AprilTag offset for the image feedback.

Reads the USB camera itself (no camera driver node), processes at most `fps` frames per second
(each resized to `width` x `height` and rotated by `rotate`, as in tools/gimbal_can/gimbal_web.py)
and publishes the largest tag36h11 tag of every processed frame on /gimbal/tag
(gimbal_interfaces/TagObservation, also when no tag is seen). The stamp is the estimated exposure
time: the ROS time the frame was grabbed minus `exposure_offset`.

The tracking calibration J (px per motor degree, gimbal_web "calibrate") is only valid for the
image size and rotation it was measured with: 960 x 540, rotate 0 on 2026-12-05.

`publish_image`: also publish the annotated frame as JPEG on /gimbal/camera/annotated/compressed
(viewing with rqt_image_view; costs CPU and bag space).

Do not run it together with gimbal_web.py or cam_stream.py (same camera).
"""
import threading
import time

import cv2
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import CompressedImage

from gimbal_interfaces.msg import TagObservation
from gimbal_vision.tag_camera import (ROTATIONS, FrameGrabber, TagDetector, annotate, find_camera, largest_tag,
                                      open_capture)

REPORT_EVERY = 10.0     # s


class VisionNode(Node):

    def __init__(self):
        super().__init__('vision')
        self.declare_parameter('device', '')                  # '' = find by camera_name in /dev/v4l/by-id
        self.declare_parameter('camera_name', 'DECXIN')
        self.declare_parameter('capture_size', [1280, 720])   # px, MJPG from the camera
        self.declare_parameter('capture_fps', 30)
        self.declare_parameter('width', 960)                  # px, processed image (= calibration)
        self.declare_parameter('height', 540)
        self.declare_parameter('rotate', 0)                   # 0, 90, 180, 270 (= calibration)
        self.declare_parameter('fps', 15.0)                   # processed frames per second
        self.declare_parameter('detect_scale', 0.5)           # tag search on a smaller image
        self.declare_parameter('tag_id', -1)                  # -1 = largest tag of any id
        self.declare_parameter('exposure_offset', 0.05)       # s, exposure before the grab time
        self.declare_parameter('opencv_threads', 2)
        self.declare_parameter('publish_image', False)
        g = lambda n: self.get_parameter(n).value  # noqa: E731

        self.size = (int(g('width')), int(g('height')))
        if g('rotate') not in ROTATIONS:
            raise ValueError(f'rotate must be one of {sorted(ROTATIONS)}')
        self.rotation = ROTATIONS[g('rotate')]
        self.period = 1.0 / min(max(g('fps'), 1.0), 30.0)
        self.tag_id, self.offset = int(g('tag_id')), float(g('exposure_offset'))
        self.detector = TagDetector(g('detect_scale'))
        cv2.setNumThreads(int(g('opencv_threads')))

        device = g('device') or find_camera(g('camera_name'))
        cap_w, cap_h = g('capture_size')
        cap_fps = g('capture_fps')

        def open_camera():     # the name lookup again on every reopen: the device number can change
            return open_capture(g('device') or find_camera(g('camera_name')), cap_w, cap_h, cap_fps)

        self.pub = self.create_publisher(TagObservation, '/gimbal/tag', 10)
        self.pub_image = (self.create_publisher(CompressedImage, '/gimbal/camera/annotated/compressed', 2)
                          if g('publish_image') else None)
        self.grabber = FrameGrabber(open_camera, lambda: self.get_clock().now().nanoseconds,
                                    log=self.get_logger().warn)
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.run, name='vision_loop', daemon=True)
        self.thread.start()
        self.get_logger().info(
            f'vision: camera {device}, {self.size[0]}x{self.size[1]} rotate {g("rotate")}, '
            f'{1.0 / self.period:.0f} fps, detect scale {g("detect_scale")}, tag id '
            f'{"any" if self.tag_id < 0 else self.tag_id}, exposure offset {self.offset * 1e3:.0f} ms')

    def run(self):
        log = self.get_logger()
        n = seen = 0
        detect_max = 0.0
        next_at, next_report = time.monotonic(), time.monotonic() + REPORT_EVERY
        while not self.stop_event.is_set():
            wait = next_at - time.monotonic()
            if wait > 0 and self.stop_event.wait(wait):
                break
            next_at = max(next_at + self.period, time.monotonic())
            got = self.grabber.next_frame(timeout=1.0)
            if got is None:
                log.warn('no camera frame for 1 s', throttle_duration_sec=5.0)
                continue
            frame, grab_ns = got
            if frame.shape[1::-1] != self.size:
                frame = cv2.resize(frame, self.size)
            if self.rotation is not None:
                frame = cv2.rotate(frame, self.rotation)
            t0 = time.monotonic()
            h, w = frame.shape[:2]
            tag = largest_tag(self.detector.detect(frame), w, h, self.tag_id)
            detect = time.monotonic() - t0
            self.publish(grab_ns, tag, w, h, detect)
            if self.pub_image is not None:
                ok, buf = cv2.imencode('.jpg', annotate(frame, tag, f'detect {detect * 1e3:.0f} ms'),
                                       [cv2.IMWRITE_JPEG_QUALITY, 70])
                if ok:
                    img = CompressedImage(format='jpeg', data=buf.tobytes())
                    img.header.stamp = Time(nanoseconds=grab_ns - int(self.offset * 1e9)).to_msg()
                    self.pub_image.publish(img)
            n += 1
            seen += tag is not None
            detect_max = max(detect_max, detect)
            if time.monotonic() >= next_report:
                log.info(f'{n / REPORT_EVERY:.1f} fps, tag in {100.0 * seen / max(n, 1):.0f} % of frames, '
                         f'detect max {detect_max * 1e3:.0f} ms, camera reopened {self.grabber.reopens}x')
                n = seen = 0
                detect_max = 0.0
                next_report = time.monotonic() + REPORT_EVERY

    def publish(self, grab_ns, tag, w, h, detect):
        m = TagObservation()
        m.header.stamp = Time(nanoseconds=grab_ns - int(self.offset * 1e9)).to_msg()
        m.header.frame_id = 'camera'
        m.width, m.height, m.detect_time = w, h, float(detect)
        if tag is None:
            m.detected, m.id = False, -1
        else:
            m.detected, m.id = True, tag['id']
            m.dx, m.dy, m.side = tag['dx'], tag['dy'], tag['side']
            m.corners = [float(v) for v in tag['corners'].ravel()]
        self.pub.publish(m)

    def destroy_node(self):
        self.stop_event.set()
        if self.thread.is_alive():
            self.thread.join(timeout=2.0)
        self.grabber.stop()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = VisionNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
