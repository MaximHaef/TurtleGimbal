#!/bin/bash
# One run of the stabilisation experiment on the gimbal Pi.
#
#   ~/exp/exp_run.sh A 1      # A = feedback_only,       run number 1
#   ~/exp/exp_run.sh B 1      # B = prediction_assisted, run number 1
#
# Needs: gimbal.launch.py running (model:=unet_s), base_command on the robot Pi, the keyboard
# node NOT running, the AprilTag in view. Stop the robot with any key (SPACE) or Ctrl-C.
# Output: ~/exp/runs/<date>_<time>_<A|B><n>/ with the bag, cam/frames.mjpg + frames.csv, meta.yaml,
# control.log. tags.csv is made afterwards on a laptop: tags_from_frames.py <run dir>.

GROUP=$1; N=$2
case "$GROUP" in
  A) MODE=feedback_only ;;
  B) MODE=prediction_assisted ;;
  *) echo "usage: $0 A|B <run number>"; exit 1 ;;
esac
[ -n "$N" ] || { echo "usage: $0 A|B <run number>"; exit 1; }

WS=$HOME/TurtleGimbal
SEQ=$HOME/exp/stab_exp_seq.yaml
export FASTRTPS_DEFAULT_PROFILES_FILE=$HOME/fastdds_eth0.xml
source $WS/install/setup.bash

if pgrep -f "base_teleop/keyboard" > /dev/null; then
  echo "ERROR: the keyboard node is running (it would also drive the robot). Quit it with q first."; exit 1
fi
for n in control_node predictor_node imu_node; do
  pgrep -f "lib/gimbal_.*/$n" > /dev/null || { echo "ERROR: $n is not running. Start gimbal.launch.py model:=unet_s first."; exit 1; }
done
if ! timeout 10 ros2 topic echo --once /base_command > /dev/null 2>&1; then
  echo "ERROR: no /base_command. Start base_command on the robot Pi first."; exit 1
fi
pgrep -f "cam_stream.py" > /dev/null && { echo "ERROR: the camera stream is running (it holds the camera). Ask Claude to stop it."; exit 1; }
MODEL=$(ros2 param get /predictor model 2>/dev/null | sed 's/.*: //')
CTRL_LOG=$(ls -t $HOME/.ros/log/python3_*.log | head -6 | xargs grep -l "gimbal_control:" | head -1)

D=$HOME/exp/runs/$(date +%Y%m%d_%H%M%S)_${GROUP}${N}
mkdir -p "$D"
echo "run $GROUP$N: mode $MODE, model $MODEL -> $D"

ros2 param set /gimbal_control mode $MODE > /dev/null || { echo "ERROR: could not set the mode"; exit 1; }
echo "mode set; warming up 12 s (robot standing)..."
sleep 12

trap true INT
python3 $HOME/exp/cam_record.py "$D/cam" > "$D/cam_record.log" 2>&1 &
TAG=$!
nice -n 10 ros2 bag record -s mcap -o "$D/bag" /gimbal/control_state /gimbal/imu_a /gimbal/prediction \
  /base_command /odom /cmd_vel /excitation/segment /rosout > "$D/bag.log" 2>&1 &
BAG=$!
sleep 6
L0=$(wc -l < "$CTRL_LOG")
echo "driving (~66 s). Any key or Ctrl-C stops the robot."
$WS/install/base_teleop/lib/base_teleop/excitation --ros-args \
  -p sequence_file:="$SEQ" -p stop_on_kobuki_events:=false
sleep 3
kill -INT $BAG 2>/dev/null; wait $BAG 2>/dev/null
kill -INT $TAG 2>/dev/null; wait $TAG 2>/dev/null
tail -n +$((L0 + 1)) "$CTRL_LOG" > "$D/control.log"

cat > "$D/meta.yaml" <<EOF
group: $GROUP
run: $N
mode: $MODE
model: $MODEL
sequence: $(basename $SEQ)
start: $(basename $D | cut -c1-15)
gimbal_voltage_note: ''   # fill in if measured
notes: ''
EOF
cp $WS/install/gimbal_bringup/share/gimbal_bringup/config/gimbal.yaml "$D/"
cp $SEQ "$D/"

echo "--- camera: $(tail -1 $D/cam_record.log)"
grep -q "cannot open" $D/cam_record.log && echo "!!! CAMERA FAILED: this run is not usable"
echo "--- control (5 s summaries):"
grep -o "$MODE:.*" "$D/control.log" | cut -c1-150
echo "done: $D"
