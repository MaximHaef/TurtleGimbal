#!/bin/bash
bash $HOME/exp/stopcam.sh
pkill -INT -f "ros2 launch gimbal_bringup" ; sleep 4
pkill -INT -f "lib/gimbal_(control|predictor|vision)/" ; sleep 2
pgrep -af "lib/gimbal_(control|predictor|vision)/|base_teleop/keyboard|exp_run" | grep -v pgrep && { echo "ERROR: still running"; exit 1; }
echo "temp $(($(cat /sys/class/thermal/thermal_zone0/temp)/1000)) C"
python3 $HOME/exp/readvolt.py | tail -3
cd $HOME/TurtleGimbal/tools/gimbal_can && timeout 40 python3 gimbal_home.py --speed 20 | tail -4
cd $HOME/TurtleGimbal/tools/gimbal_can; setsid nohup python3 cam_stream.py --device 0 --port 8080 --width 960 --height 540 > /tmp/cam_stream.log 2>&1 < /dev/null &
sleep 3; tail -1 /tmp/cam_stream.log
