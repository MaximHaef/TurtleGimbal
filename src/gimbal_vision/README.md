# gimbal_vision

The `vision` node: camera + AprilTag detection for the image feedback of `gimbal_control` (Paper_changes.md §12, ARCHITECTURE.md §4.4). Ported from `tools/gimbal_can/gimbal_web.py`, which ran the same camera code with the IMU + image feedback on the gimbal Pi on 2026-12-05.

## What it does

- Opens the USB camera itself (V4L2, MJPG 1280x720 at 30 fps). With `device: ''` it finds the camera by `camera_name` in `/dev/v4l/by-id`, because a re-plug can renumber `/dev/videoN`. A camera that delivers nothing for 2 s is opened again.
- A reader thread takes every frame off the camera queue without decoding it, and decodes only the frame that is asked for. Decoding frames that are thrown away costs CPU; leaving them queued made the detector see old frames.
- At most `fps` (15) frames per second: resize to `width` x `height` (960x540), rotate by `rotate`, find tag36h11 tags on a `detect_scale` (0.5) image.
- Publishes the largest tag (or `tag_id`) on `/gimbal/tag` (`gimbal_interfaces/TagObservation`) for every processed frame, also without a tag (`detected: false`):
  - offset from the image centre `dx` (+ right) and `dy` (+ up) in px, side length, corners;
  - stamp = grab time − `exposure_offset` (50 ms), on the gimbal Pi's ROS clock.
- Optional (`publish_image: true`): annotated JPEG on `/gimbal/camera/annotated/compressed`, for `rqt_image_view`.

`gimbal_control` turns the offset into yaw/pitch rates with the tracking calibration J (`tag_calibration_file`, px per motor degree). **J is only valid for the image size and rotation it was measured with:** 960x540, rotate 0. Keep `width`, `height` and `rotate` as they were at calibration, and calibrate again with `gimbal_web.py` after remounting the camera.

## Limits

- On the Pi 4, about 27 fps at full-size detection used about 270 % CPU, overheated and froze it. Keep `fps` at 15 and `detect_scale` at 0.5 unless the temperature allows more. Heatsink and fan.
- Never run it together with `gimbal_web.py` or `cam_stream.py`: they use the same camera.
- Parameters: `gimbal_bringup/config/gimbal.yaml`, section `vision`.

Tests (no camera needed; synthetic tags): `python3 -m pytest -p no:cacheprovider src/gimbal_vision/test/`.
