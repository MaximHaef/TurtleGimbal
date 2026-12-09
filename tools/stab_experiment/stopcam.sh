#!/bin/bash
# Stop the camera stream of home_only.sh (it holds the camera that exp_run.sh records with).
source "$(dirname "$(readlink -f "$0")")/common.sh"

stop_cam
