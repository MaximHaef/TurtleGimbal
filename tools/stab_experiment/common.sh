# Settings and helpers shared by the stabilisation experiment scripts (sourced, not run).
# The scripts run from the repo on the gimbal Pi (~/TurtleGimbal/tools/stab_experiment); nothing is
# copied to ~/exp any more, only the results go there. They never touch the robot Pi: kobuki_node,
# base_command and (with PREDICTOR=robot) the predictor are started there by hand.
#
# Defaults are series 2 (README.md "Series"). Override per call only for tests, e.g.
#   PREDICTOR=local MODEL=unet_s ./exp_prep.sh
# Series 1 (2026-12-08/09, A1, B1 in ~/exp/runs): SERIES=stab_ab1 MODEL=unet_s PREDICTOR=local RUNS=~/exp/runs

SERIES=${SERIES:-stab_ab2}        # written to meta.yaml
MODEL=${MODEL:-unet_s_all}        # predictor model of every run of the series
PREDICTOR=${PREDICTOR:-robot}     # robot: predictor on the robot Pi (gimbal_bringup predictor.launch.py)
                                  # local: predictor on the gimbal Pi, started by gimbal.launch.py
RUNS=${RUNS:-$HOME/exp/$SERIES}   # one folder per run
MIN_PRED_RATE=15                  # predictions/s at rest below which a run is refused (period 0.05 s: ~20)
MAX_CLOCK_MS=10                 # |receive time - /base_command stamp| above this: clocks not synced
VISION_GAIN=0.2                   # image feedback of the series (gimbal.yaml vision_gain); series 1 had none
MIN_TAG_RATE=10                   # /gimbal/tag frames/s at rest below which a run is refused (vision fps 15)
MIN_TAG_SEEN=80                   # % of those frames that must contain the tag

EXP_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
WS=$(cd "$EXP_DIR/../.." && pwd)
LAUNCH_LOG=/tmp/gimbal_launch.log
CAM_LOG=/tmp/cam_stream.log
GIMBAL_NODES='lib/gimbal_(control|predictor|vision)/'
BAG_TOPICS="/gimbal/control_state /gimbal/imu_a /gimbal/prediction /gimbal/physical_prediction /gimbal/tag \
  /base_command /odom /cmd_vel /rosout"   # exp_run.sh adds /excitation/segment
ROBOT_PREDICTOR_CMD="ros2 launch gimbal_bringup predictor.launch.py model:=$MODEL threads:=1 cpus:=2,3"

[ -f "$HOME/fastdds_eth0.xml" ] && export FASTRTPS_DEFAULT_PROFILES_FILE=$HOME/fastdds_eth0.xml
source "$WS/install/setup.bash"
export PYTHONUNBUFFERED=1
export LC_NUMERIC=C           # decimal point in awk/printf, whatever the locale

case "$PREDICTOR" in
  robot|local) ;;
  *) echo "ERROR: PREDICTOR must be robot or local, not '$PREDICTOR'"; exit 1 ;;
esac

temp() { echo "temp $(($(cat /sys/class/thermal/thermal_zone0/temp) / 1000)) C"; }

stop_cam() {
  pkill -INT -f '^python3 cam_stream.py'; sleep 2; pkill -KILL -f '^python3 cam_stream.py'
  if pgrep -af '^python3 cam_stream.py'; then echo "ERROR: camera stream still running"; return 1; fi
  echo "camera stream stopped"
}

start_cam() {  # camera stream on port 8080, for aiming at the tag only (holds the camera)
  (cd "$WS/tools/gimbal_can" && setsid nohup python3 cam_stream.py --device 0 --port 8080 \
     --width 960 --height 540 > "$CAM_LOG" 2>&1 < /dev/null &)
  sleep 3; tail -1 "$CAM_LOG"
}

stop_launch() {  # the gimbal Pi's launch; a predictor on the robot Pi keeps running
  pkill -INT -f 'ros2 launch gimbal_bringup'; sleep 4
  pkill -INT -f "$GIMBAL_NODES"; sleep 2
  if pgrep -af "$GIMBAL_NODES"; then echo "ERROR: gimbal nodes still running"; return 1; fi
  echo "gimbal launch stopped"
}

home() {  # temperature, motor supply, then home roll -> pitch -> yaw (the motors move)
  temp
  python3 "$EXP_DIR/readvolt.py" | tail -3
  (set -o pipefail; cd "$WS/tools/gimbal_can" && timeout 40 python3 gimbal_home.py --speed 20 | tail -4)
}

start_launch() {  # gimbal.launch.py in the background; waits for the control loop
  if pgrep -f 'lib/gimbal_control/control_node' > /dev/null; then echo "ERROR: launch already running"; return 1; fi
  local args="model:=$MODEL"
  [ "$PREDICTOR" = robot ] && args="$args predictor:=false"
  echo "ros2 launch gimbal_bringup gimbal.launch.py $args"
  setsid nohup ros2 launch gimbal_bringup gimbal.launch.py $args > "$LAUNCH_LOG" 2>&1 < /dev/null &
  for _ in $(seq 1 30); do sleep 1; grep -q "control loop running" "$LAUNCH_LOG" && break; done
  if ! grep -m1 "control loop running" "$LAUNCH_LOG" | cut -c1-140; then
    echo "ERROR: launch did not start"; tail -5 "$LAUNCH_LOG"; return 1
  fi
}

check_predictor_host() {  # the predictor runs where PREDICTOR says (local process or not)
  local local_pid
  local_pid=$(pgrep -f 'lib/gimbal_predictor/predictor_node')
  if [ "$PREDICTOR" = robot ] && [ -n "$local_pid" ]; then
    echo "ERROR: PREDICTOR=robot, but a predictor also runs on this Pi (stoplaunch.sh, then exp_prep.sh)"; return 1
  fi
  if [ "$PREDICTOR" = local ] && [ -z "$local_pid" ]; then
    echo "ERROR: PREDICTOR=local, but no predictor runs on this Pi (exp_prep.sh)"; return 1
  fi
}

exp_check() {  # exp_check.py in one low-priority process (the ros2 CLI overloaded the control loop)
  nice -n 19 python3 "$EXP_DIR/exp_check.py" --model "$MODEL" --min-rate "$MIN_PRED_RATE" \
    --max-clock-ms "$MAX_CLOCK_MS" --start-hint "$ROBOT_PREDICTOR_CMD" --vision-gain "$VISION_GAIN" \
    --min-tag-rate "$MIN_TAG_RATE" --min-tag-seen "$MIN_TAG_SEEN" "$@"
}

check_image_feedback_loaded() {  # gimbal_control's start line says whether the tag calibration loaded
  local line
  line=$(grep -m1 "gimbal_control: period" "$LAUNCH_LOG" 2>/dev/null)
  if ! echo "$line" | grep -q "image feedback gain"; then
    echo "ERROR: gimbal_control runs without image feedback:"
    grep -E "tag calibration|tag_calibration_file" "$LAUNCH_LOG" | tail -2 | cut -c1-200
    echo "       (calibration ~/gimbal_can/track_calib.json missing or unreadable: gimbal_web.py, calibrate)"
    return 1
  fi
  echo "image feedback: on (gain $VISION_GAIN)"
}

check_inputs() {  # all checks: predictor host, image feedback loaded, /base_command + clocks, predictor +
                  # model, prediction rate, tag rate. Optional: --meta FILE (results as YAML lines for meta.yaml)
  check_predictor_host || return 1
  check_image_feedback_loaded || return 1
  echo "predictor host: $PREDICTOR Pi"
  exp_check "$@"
}

# Single checks (exp_panel.py uses them); each is one exp_check.py process.
check_base_command() { exp_check --only base_command; }
check_predictor() { check_predictor_host && exp_check --only predictor; }
check_prediction_rate() { exp_check --only rate; }
check_tag() { exp_check --only tag; }
prediction_rate() { exp_check --only rate --rate-only; }   # predictions/s, number only

control_log() {  # output of the running gimbal.launch.py (started by launch_bg.sh), with the 5 s summaries
  if ! grep -q "control loop running" "$LAUNCH_LOG" 2>/dev/null; then
    echo "ERROR: $LAUNCH_LOG has no running launch; start it with exp_prep.sh or launch_bg.sh" >&2; return 1
  fi
  echo "$LAUNCH_LOG"
}
