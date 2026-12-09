#!/bin/bash
export FASTRTPS_DEFAULT_PROFILES_FILE=$HOME/fastdds_eth0.xml
source $HOME/TurtleGimbal/install/setup.bash
pgrep -f "lib/gimbal_control/control_node" >/dev/null && { echo "launch already running"; exit 1; }
setsid nohup ros2 launch gimbal_bringup gimbal.launch.py model:=unet_s > /tmp/gimbal_launch.log 2>&1 < /dev/null &
for i in $(seq 1 30); do sleep 1; grep -q "control loop running" /tmp/gimbal_launch.log && break; done
grep -m1 "control loop running" /tmp/gimbal_launch.log | cut -c1-140 || { echo "ERROR: launch did not start"; tail -5 /tmp/gimbal_launch.log; exit 1; }
sleep 10
grep "feedback_only:" /tmp/gimbal_launch.log | tail -1 | cut -c1-160
echo "temp $(($(cat /sys/class/thermal/thermal_zone0/temp)/1000)) C"
echo READY
