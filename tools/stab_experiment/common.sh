# Settings and helpers shared by the stabilisation experiment scripts (sourced, not run).
# The scripts run from the repo on the gimbal Pi (~/TurtleGimbal/tools/stab_experiment); nothing is
# copied to ~/exp any more, only the results go there. They never touch the robot Pi: kobuki_node,
# base_command and (with PREDICTOR=robot) the predictor are started there by hand.
#
# Defaults are series 2 (README.md "Series"). Override per call only for tests, e.g.
#   PREDICTOR=local MODEL=unet_s ./exp_prep.sh
# Series 1 (2026-12-08/09, A1, B1 in ~/exp/runs): SERIES=stab_ab1 MODEL=unet_s PREDICTOR=local RUNS=~/exp/runs

SERIES=${SERIES:-stab_ab2}        # written to meta.yaml
MODEL=${MODEL:-unet_m_all}        # predictor model of every run of the series
PREDICTOR=${PREDICTOR:-robot}     # robot: predictor on the robot Pi (gimbal_bringup predictor.launch.py)
                                  # local: predictor on the gimbal Pi, started by gimbal.launch.py
RUNS=${RUNS:-$HOME/exp/$SERIES}   # one folder per run
MIN_PRED_RATE=15                  # predictions/s at rest below which a run is refused (period 0.05 s: ~20)
MAX_CLOCK_MS=10                 # |receive time - /base_command stamp| above this: clocks not synced

EXP_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
WS=$(cd "$EXP_DIR/../.." && pwd)
LAUNCH_LOG=/tmp/gimbal_launch.log
CAM_LOG=/tmp/cam_stream.log
GIMBAL_NODES='lib/gimbal_(control|predictor|vision)/'
ROBOT_PREDICTOR_CMD="ros2 launch gimbal_bringup predictor.launch.py model:=$MODEL threads:=1 cpus:=3"

[ -f "$HOME/fastdds_eth0.xml" ] && export FASTRTPS_DEFAULT_PROFILES_FILE=$HOME/fastdds_eth0.xml
source "$WS/install/setup.bash"
export PYTHONUNBUFFERED=1
export LC_NUMERIC=C           # decimal point in awk/printf, whatever the locale

case "$PREDICTOR" in
  robot|local) ;;
  *) echo "ERROR: PREDICTOR must be robot or local, not '$PREDICTOR'"; exit 1 ;;
esac

temp() { echo "temp $(($(cat /sys/class/thermal/thermal_zone0/temp) / 1000)) C"; }

param() {  # param <node> <name>: value of a ROS parameter, empty if not available
  ros2 param get "$1" "$2" 2>/dev/null | sed 's/^[A-Za-z ]* value is: //'
}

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

check_predictor() {  # exactly one /predictor, where PREDICTOR says, with model MODEL
  local n local_pid model
  local_pid=$(pgrep -f 'lib/gimbal_predictor/predictor_node')
  if [ "$PREDICTOR" = robot ] && [ -n "$local_pid" ]; then
    echo "ERROR: PREDICTOR=robot, but a predictor also runs on this Pi (stoplaunch.sh, then exp_prep.sh)"; return 1
  fi
  if [ "$PREDICTOR" = local ] && [ -z "$local_pid" ]; then
    echo "ERROR: PREDICTOR=local, but no predictor runs on this Pi (exp_prep.sh)"; return 1
  fi
  n=$(ros2 node list --no-daemon --spin-time 3 2>/dev/null | grep -cx /predictor)
  if [ "$n" -eq 0 ]; then
    echo "ERROR: no /predictor. Start it on the robot Pi:  $ROBOT_PREDICTOR_CMD"
    echo "       (or run the scripts with PREDICTOR=local)"; return 1
  fi
  if [ "$n" -gt 1 ]; then echo "ERROR: $n nodes named /predictor; stop all but one"; return 1; fi
  model=$(param /predictor model)
  if [ "$model" != "$MODEL" ]; then
    echo "ERROR: the predictor uses model '$model', the experiment '$MODEL'"; return 1
  fi
  echo "predictor: $PREDICTOR Pi, model $model, M $(param /predictor num_samples), period $(param /predictor predictor_period) s"
}

check_base_command() {  # /base_command arrives at ~50 Hz and the Pis' clocks agree (chrony)
  python3 - "$MAX_CLOCK_MS" <<'EOF'
import sys, time
import rclpy
from geometry_msgs.msg import TwistStamped
limit_ms = float(sys.argv[1])
rclpy.init()
node = rclpy.create_node('exp_base_command_check')
ages = []
node.create_subscription(TwistStamped, '/base_command',
                         lambda m: ages.append(time.time() - m.header.stamp.sec - m.header.stamp.nanosec * 1e-9), 10)
end = time.time() + 5
while time.time() < end and len(ages) < 100:
    rclpy.spin_once(node, timeout_sec=0.1)
if len(ages) < 10:
    print('ERROR: no /base_command. Start base_command on the robot Pi first '
          '(ros2 launch base_command base_command.launch.py)')
    sys.exit(1)
ages.sort()
age_ms = 1e3 * ages[len(ages) // 2]
print(f'/base_command: {len(ages)} messages, receive time - stamp {age_ms:+.1f} ms (median)')
if abs(age_ms) > limit_ms:
    print(f'ERROR: more than {limit_ms:.0f} ms: the Pis clocks are not synced (chronyc tracking, NETWORK.md)')
    sys.exit(1)
EOF
}

prediction_rate() {  # predictions/s on /gimbal/prediction over ~5 s (0 if none)
  timeout -s INT 6 ros2 topic hz /gimbal/prediction 2>/dev/null |
    awk '/average rate/ {r = $3} END {printf "%.1f\n", r + 0}'
}

check_prediction_rate() {
  local rate
  rate=$(prediction_rate)
  echo "/gimbal/prediction: $rate /s"
  if awk "BEGIN {exit !($rate < $MIN_PRED_RATE)}"; then
    echo "ERROR: fewer than $MIN_PRED_RATE predictions/s (predictor log: 'inference took', 'no context')"; return 1
  fi
}

control_log() {  # output of the running gimbal.launch.py (started by launch_bg.sh), with the 5 s summaries
  if ! grep -q "control loop running" "$LAUNCH_LOG" 2>/dev/null; then
    echo "ERROR: $LAUNCH_LOG has no running launch; start it with exp_prep.sh or launch_bg.sh" >&2; return 1
  fi
  echo "$LAUNCH_LOG"
}

predictor_meta() {  # predictor parameters as YAML lines, for meta.yaml
  local p
  for p in model num_samples predictor_period inference_threads mounting_file; do
    echo "  $p: '$(param /predictor $p)'"
  done
}
