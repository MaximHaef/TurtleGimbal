#!/bin/bash
# Start gimbal.launch.py in the background (output in /tmp/gimbal_launch.log), wait for the control
# loop, then check /base_command, the predictor and the prediction rate. Ends with READY.
# With PREDICTOR=robot the gimbal Pi starts no predictor (predictor:=false).
source "$(dirname "$(readlink -f "$0")")/common.sh"

start_launch || exit 1
sleep 10
grep "feedback_only:" "$LAUNCH_LOG" | tail -1 | cut -c1-160
temp
check_base_command || exit 1
check_predictor || exit 1
check_prediction_rate || exit 1
echo READY
