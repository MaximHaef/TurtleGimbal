#!/bin/bash
# Stop the camera stream of home_only.sh (it holds the camera the vision node of the launch needs).
source "$(dirname "$(readlink -f "$0")")/common.sh"

stop_cam
