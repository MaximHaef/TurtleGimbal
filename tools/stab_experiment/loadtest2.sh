#!/bin/bash
export FASTRTPS_DEFAULT_PROFILES_FILE=$HOME/fastdds_eth0.xml
source $HOME/TurtleGimbal/install/setup.bash
L=$(ls -t $HOME/.ros/log/python3_*.log | head -6 | xargs grep -l "gimbal_control:" | head -1)
P=$(ls -t $HOME/.ros/log/python3_*.log | head -6 | xargs grep -l "\[predictor\]" | head -1)
ros2 param set /gimbal_control mode prediction_assisted >/dev/null
stats() { tail -n +$((L0+1)) $L | grep -o "prediction_assisted:.*" | cut -c22-125; tail -n +$((P0+1)) $P | grep -o "\[predictor\]: [a-z].\{0,40\}" | sort | uniq -c; }
sleep 6
echo "== nothing extra"; L0=$(wc -l < $L); P0=$(wc -l < $P); sleep 11; stats
echo "== tag logger only (10 fps)"; L0=$(wc -l < $L); P0=$(wc -l < $P)
nice -n 10 python3 $HOME/exp/tag_logger.py /tmp/lt.csv --fps 10 > /dev/null 2>&1 & T=$!; sleep 11; kill -INT $T; wait $T; stats
echo "== bag only"; L0=$(wc -l < $L); P0=$(wc -l < $P)
nice -n 10 ros2 bag record -s mcap -o /tmp/lt2_$$ /gimbal/control_state /gimbal/imu_a /gimbal/prediction /base_command /odom /cmd_vel /rosout > /dev/null 2>&1 & B=$!; sleep 11; kill -INT $B; wait $B; stats; rm -rf /tmp/lt2_$$
ros2 param set /gimbal_control mode feedback_only >/dev/null
