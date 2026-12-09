#!/bin/bash
pkill -INT -f "ros2 launch gimbal_bringup"; sleep 4
pkill -INT -f "lib/gimbal_(control|predictor|vision)/"; sleep 2
pgrep -af "lib/gimbal_" | grep -v pgrep || echo "launch stopped"
for i in 1 2 3 4; do echo "temp $(($(cat /sys/class/thermal/thermal_zone0/temp)/1000)) C"; sleep 15; done
