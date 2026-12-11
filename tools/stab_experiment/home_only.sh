#!/bin/bash
# Stop the gimbal launch, home the gimbal (the motors move) and start the camera stream on port 8080
# for aiming the robot at the tag. Afterwards: stopcam.sh, then exp_prep.sh or launch_bg.sh.
source "$(dirname "$(readlink -f "$0")")/common.sh"

stop_cam || exit 1
stop_launch || exit 1
home || { echo "ERROR: homing failed"; exit 1; }
start_cam
