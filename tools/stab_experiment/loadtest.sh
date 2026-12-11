#!/bin/bash
# CPU load test of a run without driving: control loop, prediction rate and tag rate, first with the launch
# alone (control, IMU, vision node with live tag detection), then with the bag as in exp_run.sh.
# Needs exp_prep.sh READY; the robot stands still, the tag in view.
# Sets prediction_assisted for the test and feedback_only afterwards.
source "$(dirname "$(readlink -f "$0")")/common.sh"

pgrep -f 'lib/gimbal_control/control_node' > /dev/null || { echo "ERROR: launch not running (exp_prep.sh)"; exit 1; }
pgrep -f '^python3 cam_stream.py' > /dev/null && { echo "ERROR: the camera stream holds the camera. Run stopcam.sh."; exit 1; }
CTRL_LOG=$(control_log) || exit 1
TMP=/tmp/loadtest_$$; mkdir -p "$TMP"

ros2 param set /gimbal_control mode prediction_assisted > /dev/null
stats() {  # control summaries since line L0, and the prediction rate now
  tail -n +$((L0 + 1)) "$CTRL_LOG" | grep -o "prediction_assisted:.*" | cut -c1-150
  tail -n +$((L0 + 1)) "$CTRL_LOG" | grep -o "\[vision\].*fps, tag in.*" | cut -c1-150
  echo "  /gimbal/prediction: $(prediction_rate) /s"
}
sleep 6

echo "== launch only (predictor on the $PREDICTOR Pi)"
L0=$(wc -l < "$CTRL_LOG"); sleep 21; stats

echo "== + bag (as in exp_run.sh)"
L0=$(wc -l < "$CTRL_LOG")
nice -n 10 ros2 bag record -s mcap -o "$TMP/bag" $BAG_TOPICS > /dev/null 2>&1 & BAG=$!
sleep 21; stats
kill -INT $BAG; wait $BAG

ros2 param set /gimbal_control mode feedback_only > /dev/null
rm -rf "$TMP"
temp
