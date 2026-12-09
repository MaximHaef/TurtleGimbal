#!/bin/bash
# One run of the stabilisation experiment on the gimbal Pi.
#
#   ./exp_run.sh A 1      # A = feedback_only,       run number 1
#   ./exp_run.sh B 1      # B = prediction_assisted, run number 1
#
# Needs: exp_prep.sh (or launch_bg.sh) ended with READY, base_command on the robot Pi, the predictor
# where PREDICTOR says (default: robot Pi) with model MODEL (default unet_s_all), the keyboard node and the
# camera stream NOT running, the AprilTag in view. Stop the robot with any key (SPACE) or Ctrl-C.
# Both groups run with the image feedback (series 2): the launch's vision node holds the camera and
# publishes the tag offset on /gimbal/tag, which gimbal_control uses and the bag records (the error measure).
# Output: ~/exp/<series>/<date>_<time>_<A|B><n>/ with the bag, meta.yaml, control.log (launch output
# during the run, incl. the vision node's 10 s summaries).
source "$(dirname "$(readlink -f "$0")")/common.sh"

GROUP=$1; N=$2
case "$GROUP" in
  A) MODE=feedback_only ;;
  B) MODE=prediction_assisted ;;
  *) echo "usage: $0 A|B <run number>"; exit 1 ;;
esac
[ -n "$N" ] || { echo "usage: $0 A|B <run number>"; exit 1; }
SEQ=$EXP_DIR/stab_exp_seq.yaml

# --- checks before anything moves
if pgrep -f "base_teleop/keyboard" > /dev/null; then
  echo "ERROR: the keyboard node is running (it would also drive the robot). Quit it with q first."; exit 1
fi
for n in control_node imu_node; do
  pgrep -f "lib/gimbal_control/$n" > /dev/null || { echo "ERROR: $n is not running. Run exp_prep.sh first."; exit 1; }
done
pgrep -f '^python3 cam_stream.py' > /dev/null && { echo "ERROR: the camera stream holds the camera. Run stopcam.sh."; exit 1; }
pgrep -f 'tag_logger.py' > /dev/null && { echo "ERROR: tag_logger.py holds the camera. Quit it."; exit 1; }
pgrep -f 'lib/gimbal_vision/vision_node' > /dev/null || { echo "ERROR: the vision node is not running (launch log)"; exit 1; }
CHECKS=/tmp/exp_checks.yaml
check_inputs --meta "$CHECKS" || exit 1
CTRL_LOG=$(control_log) || exit 1

D=$RUNS/$(date +%Y%m%d_%H%M%S)_${GROUP}${N}
mkdir -p "$D"
echo "run $GROUP$N: mode $MODE, model $MODEL, predictor on the $PREDICTOR Pi -> $D"
{
  echo "series: $SERIES"
  echo "group: $GROUP"
  echo "run: $N"
  echo "mode: $MODE"
  echo "model: $MODEL"
  echo "image_feedback: on       # vision_gain $VISION_GAIN, both groups; parameters below"
  echo "predictor_host: $PREDICTOR      # robot = robot Pi (predictor.launch.py), local = gimbal Pi"
  cat "$CHECKS"                       # predictor parameters, prediction rate at rest, /base_command timing
  echo "sequence: $(basename "$SEQ")"
  echo "start: $(basename "$D" | cut -c1-15)"
  echo "temp_start: '$(temp)'"
} > "$D/meta.yaml"

# --- run
ros2 param set /gimbal_control mode $MODE > /dev/null || { echo "ERROR: could not set the mode"; exit 1; }
echo "mode set; warming up 12 s (robot standing)..."
sleep 12

trap true INT
nice -n 10 ros2 bag record -s mcap -o "$D/bag" $BAG_TOPICS /excitation/segment > "$D/bag.log" 2>&1 &
BAG=$!
sleep 6
L0=$(wc -l < "$CTRL_LOG")
echo "driving (~66 s). Any key or Ctrl-C stops the robot."
"$WS/install/base_teleop/lib/base_teleop/excitation" --ros-args \
  -p sequence_file:="$SEQ" -p stop_on_kobuki_events:=false
sleep 3
kill -INT $BAG 2>/dev/null; wait $BAG 2>/dev/null
tail -n +$((L0 + 1)) "$CTRL_LOG" > "$D/control.log"

# --- afterwards
{
  echo "temp_end: '$(temp)'"
  echo "gimbal_voltage_note: ''   # fill in if measured"
  echo "notes: ''"
} >> "$D/meta.yaml"
cp "$WS/install/gimbal_bringup/share/gimbal_bringup/config/gimbal.yaml" "$D/"
cp "$SEQ" "$D/"

echo "--- vision (10 s summaries):"
grep -o "\[vision\].*fps, tag in.*" "$D/control.log" | cut -c1-150
grep -qE "\[vision\].*(no camera frame|camera lost)" "$D/control.log" && echo "!!! CAMERA FAILED during the run: check control.log"
echo "--- control (5 s summaries):"
grep -o "$MODE:.*" "$D/control.log" | cut -c1-150
echo "done: $D   (predictor messages, also from the robot Pi, are in the bag's /rosout)"
