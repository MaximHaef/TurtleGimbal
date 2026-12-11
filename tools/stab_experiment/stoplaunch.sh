#!/bin/bash
# Stop the gimbal launch on this Pi and watch the temperature for a minute (the Pi 4 reaches ~80 °C if
# the launch runs between runs). A predictor on the robot Pi keeps running; it idles without IMU A.
source "$(dirname "$(readlink -f "$0")")/common.sh"

stop_launch
for _ in 1 2 3 4; do temp; sleep 15; done
