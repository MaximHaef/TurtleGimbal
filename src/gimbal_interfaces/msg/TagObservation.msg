# The largest AprilTag (tag36h11) in one processed camera frame (vision node, ARCHITECTURE.md 4.4).
# Published for every processed frame, also without a tag (detected = false), so the controller
# knows the tag is gone. Pixels of the processed image (width x height, after resize and rotation).

std_msgs/Header header        # stamp = estimated exposure time: grab time - exposure_offset (gimbal Pi clock)
bool detected
int32 id                      # tag id (-1 without a tag)
float64 dx                    # px, tag centre - image centre, + = right on the screen
float64 dy                    # px, image centre - tag centre, + = up on the screen
float64 side                  # px, mean side length
float32[8] corners            # px, x0 y0 x1 y1 x2 y2 x3 y3 in image coordinates (y down)
uint32 width                  # px, processed image
uint32 height
float64 detect_time           # s, tag search on this frame
