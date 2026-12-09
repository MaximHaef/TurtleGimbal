#!/bin/bash
# Before each run: stop the camera stream and the gimbal launch, home the gimbal (the motors move),
# start gimbal.launch.py again in the background and check the inputs. Ends with READY.
#
#   ./exp_prep.sh                     # predictor on the robot Pi (default), model unet_s
#   PREDICTOR=local ./exp_prep.sh     # predictor on the gimbal Pi
#
# With PREDICTOR=robot, start it on the robot Pi first (by hand, see README.md):
#   ros2 launch gimbal_bringup predictor.launch.py model:=unet_s cpus:=3
source "$(dirname "$(readlink -f "$0")")/common.sh"

stop_cam || exit 1
stop_launch || exit 1
home || { echo "ERROR: homing failed"; exit 1; }
"$EXP_DIR/launch_bg.sh"
