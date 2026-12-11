#!/bin/bash
# Before each run: stop the camera stream and the gimbal launch, home the gimbal (the motors move),
# start gimbal.launch.py again in the background and check the inputs. Ends with READY.
#
#   ./exp_prep.sh                     # series 2: predictor on the robot Pi, model unet_s_all
#
# Start the predictor on the robot Pi first (by hand, see README.md "Procedure per session"):
#   ros2 launch gimbal_bringup predictor.launch.py model:=unet_s_all threads:=1 cpus:=2,3
source "$(dirname "$(readlink -f "$0")")/common.sh"

stop_cam || exit 1
stop_launch || exit 1
home || { echo "ERROR: homing failed"; exit 1; }
"$EXP_DIR/launch_bg.sh"
