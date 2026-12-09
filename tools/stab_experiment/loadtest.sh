#!/bin/bash
# CPU load test of a run without driving: control loop and prediction rate, first alone, then with the
# camera recorder and the bag as in exp_run.sh. Needs exp_prep.sh READY; the robot stands still.
# Sets prediction_assisted for the test and feedback_only afterwards.
source "$(dirname "$(readlink -f "$0")")/common.sh"

pgrep -f 'lib/gimbal_control/control_node' > /dev/null || { echo "ERROR: launch not running (exp_prep.sh)"; exit 1; }
pgrep -f '^python3 cam_stream.py' > /dev/null && { echo "ERROR: the camera stream holds the camera. Run stopcam.sh."; exit 1; }
CTRL_LOG=$(control_log) || exit 1
TMP=/tmp/loadtest_$$; mkdir -p "$TMP"

ros2 param set /gimbal_control mode prediction_assisted > /dev/null
stats() {  # control summaries since line L0, and the prediction rate now
  tail -n +$((L0 + 1)) "$CTRL_LOG" | grep -o "prediction_assisted:.*" | cut -c1-150
  echo "  /gimbal/prediction: $(prediction_rate) /s"
}
sleep 6

echo "== launch only (predictor on the $PREDICTOR Pi)"
L0=$(wc -l < "$CTRL_LOG"); sleep 11; stats

echo "== + camera recorder + bag (as in exp_run.sh)"
L0=$(wc -l < "$CTRL_LOG")
python3 "$EXP_DIR/cam_record.py" "$TMP/cam" > "$TMP.cam.log" 2>&1 & CAM=$!
nice -n 10 ros2 bag record -s mcap -o "$TMP/bag" /gimbal/control_state /gimbal/imu_a /gimbal/prediction \
  /gimbal/physical_prediction /base_command /odom /cmd_vel /rosout > /dev/null 2>&1 & BAG=$!
sleep 15; stats
kill -INT $BAG; wait $BAG; kill -INT $CAM; wait $CAM
tail -1 "$TMP.cam.log"

ros2 param set /gimbal_control mode feedback_only > /dev/null
rm -rf "$TMP" "$TMP.cam.log"
temp
