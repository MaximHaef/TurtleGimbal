# Predictor on the robot Pi: deployment checklist

The gimbal Pi has too little CPU to run the predictor and vision at the same time. This checklist moves the predictor to the robot (Kobuki) Pi, which otherwise only runs `kobuki_node` and `base_command`. Everything else stays on the gimbal Pi. The steps are run by hand; nothing in the repo deploys to the robot Pi.

```
robot Pi:   kobuki_node, base_command ──/base_command, /odom (local)──► predictor
                                                                          │   ▲
                                                    /gimbal/prediction ───┘   └─── /gimbal/imu_a (cable, 100 Hz)
gimbal Pi:  imu_node, gimbal_control, vision, rosbag      ◄──────────────────────── (cable)
```

What changes: `/base_command` and `/odom` no longer cross the cable, IMU A does. chrony is still needed, as before: IMU A (gimbal Pi stamps) is compared with t_k (robot Pi stamp).

**Risk:** the robot Pi also runs the robot's stop on timeout (`base_command`, `kobuki_node`). If the predictor overloads or overheats it, that stop is delayed, and if the Pi freezes, the stop freezes with it. So the predictor runs with few threads, at low priority (`nice 10`), optionally on fixed cores, and section 3 is done with the **wheels lifted** before the robot drives with the predictor.

## Before you start

- [ ] Laptop: repo on the commit to deploy, `git status` clean. The gimbal Pi is on the **same commit**: `gimbal_interfaces` must be identical on both Pis, or `/gimbal/prediction` does not connect (no error is shown).
- [ ] SSH works to both Pis (Wi-Fi addresses can change, check `ip -4 addr` on the Pi). The robot Pi has internet for `pip`.
- [ ] Ethernet cable plugged in, chrony synced: `chronyc tracking` on the robot Pi shows `Leap status: Normal` and `System time` below 0.001 s.

## 1. Check the robot Pi hardware

On the robot Pi:

```bash
cat /proc/device-tree/model; echo; uname -m; nproc; free -h; vcgencmd get_throttled
```

- [ ] `uname -m` is `aarch64`. If it is `armv7l` (32-bit OS), **stop**: ONNX Runtime has no pip wheel for it.
- [ ] Note the model (Pi 3 / Pi 4 / ...) and `nproc`. A Pi 3 is roughly 2–3× slower than the gimbal Pi 4.
- [ ] `throttled=0x0`. Anything else means it is already throttling (power or heat): fix that first. `VCHI initialization failed` means the user may not open `/dev/vchiq`: use `sudo vcgencmd ...`, or `sudo usermod -aG video $USER` once and log in again. Temperature without vcgencmd: `cat /sys/class/thermal/thermal_zone0/temp` (m°C).

Result 2026-12-09: Raspberry Pi 4 Model B Rev 1.5, `aarch64`, 4 cores, 3.7 GiB RAM (3.0 GiB available with `kobuki_node` and `base_command` running); same CPU as the gimbal Pi.

## 2. Copy, install, build

- [ ] From the repo root on the laptop (adjust the address if it changed):

    ```bash
    rsync -av --exclude __pycache__ src/gimbal_interfaces src/gimbal_predictor src/gimbal_bringup \
        hungchun@192.168.50.175:~/kobuki_ws/src/
    ```

    `gimbal_bringup` is copied for `gimbal.yaml`, the IMU A mounting file and `predictor.launch.py`; only `predictor.launch.py` is used there.

- [ ] On the robot Pi, install ONNX Runtime with numpy pinned below 2 (numpy 2 breaks ROS Humble):

    ```bash
    pip install --user onnxruntime "numpy<2"
    python3 -c "import numpy, onnxruntime; print(numpy.__version__, onnxruntime.__version__)"
    ```

    The first number must start with `1.`.

- [ ] Build (several minutes; `gimbal_interfaces` generates the messages):

    ```bash
    cd ~/kobuki_ws && source /opt/ros/humble/setup.bash
    colcon build --packages-select gimbal_interfaces gimbal_predictor gimbal_bringup
    source install/setup.bash
    ros2 interface list | grep gimbal_interfaces
    ```

    Lists `gimbal_interfaces/msg/BaseMotionCandidates` and `.../BaseMotionPrediction`. `base_command` and `kobuki_node` keep running during the build; nothing of theirs is rebuilt.

- [ ] Same messages on both Pis. Run on each Pi (robot Pi `~/kobuki_ws`, gimbal Pi `~/TurtleGimbal`) and compare the checksums; they must be equal:

    ```bash
    md5sum install/gimbal_interfaces/share/gimbal_interfaces/msg/*.msg
    ```

    If they differ, the gimbal Pi is on another commit: bring both onto the same one and rebuild.

## 3. Load test, wheels lifted

Robot on blocks, wheels off the ground, Kobuki switched on. `kobuki_node` and `base_command` started on the robot Pi: if `systemctl status base_command` shows no such unit (the systemd service of `src/base_command/README.md` step 5 is not installed), run `source ~/kobuki_ws/install/setup.bash && ros2 launch base_command base_command.launch.py` in its own terminal. Check on the gimbal Pi: `ros2 topic hz /base_command` shows about 50 Hz. Two more SSH terminals on the robot Pi.

- [ ] Terminal 1, inference time of the model to be used (here `unet_s_all`, M = 8; `unet_m_all` for comparison), 1 and 2 threads:

    ```bash
    nice -n 10 ros2 run gimbal_predictor bench_models unet_s_all unet_m_all --threads 1 2 --samples 4 8 --reps 30 --csv ~/bench_robot.csv
    ```

    Note the median and p95 per row. The predictor period must be longer than p95; the horizon budget needs p95 ≤ ~70 ms (models/README.md). Choose:
    - p95 (1 thread, M = 8) < 45 ms → keep `period` 0.05, `threads` 1.
    - otherwise 2 threads, or `period:=0.1`, or `samples:=4`.

    Give the predictor **two cores** (`cpus:=2,3`) even with 1 thread: besides inference it has a Python thread that receives ~200 messages/s. Pinned to one core (`cpus:=3`) that thread fell behind and dropped `/base_command` messages (`no context: command gap > 0.05 s`, 2026-12-09).
- [ ] Terminal 1, 5 minutes of sustained load with that choice, e.g.:

    ```bash
    taskset -c 2,3 nice -n 10 ros2 run gimbal_predictor bench_models unet_s_all --threads 1 --samples 8 --sustain 300
    ```

    Meanwhile in terminal 2: `ros2 topic hz /commands/velocity` stays at about 50 Hz while a `/cmd_vel` source runs (e.g. `ros2 run base_teleop keyboard` on the gimbal Pi, key held; the wheels turn in the air), and `vcgencmd measure_temp; vcgencmd get_throttled` at the end shows below ~80 °C and `throttled=0x0`. The median at the end must not have crept up.
- [ ] Stop test under load: with the sustained benchmark running and the wheels turning, release the key: the wheels stop within about 0.6 s. Then unplug the Ethernet cable while driving: the wheels stop. Plug it back in.

If any of these fail (rate drops, throttling, late stop), **stop here**: the predictor does not fit on the robot Pi at this setting. Try a smaller setting (`samples:=4`, `period:=0.1`, model `unet_s`) and repeat section 3.

## 4. Run the predictor on the robot Pi

- [ ] Robot Pi, with the setting chosen in section 3 (the defaults are `threads:=1`, `nice:=10`; the rest comes from `gimbal.yaml`):

    ```bash
    source ~/kobuki_ws/install/setup.bash
    ros2 launch gimbal_bringup predictor.launch.py model:=unet_s_all threads:=1 cpus:=2,3
    ```

    The first line says `predictor started: period ... model 'unet_s_all' (unet, flow, N 4, M 8)` and `R_BA from .../kobuki_ws/install/gimbal_bringup/share/gimbal_bringup/config/imu_a_mounting.yaml` (the gimbal Pi path in `gimbal.yaml` does not exist here, so the copy installed with `gimbal_bringup` is used). `no current /base_command` repeats until a command source runs; `no context` until IMU A arrives.
- [ ] Gimbal Pi, everything except the predictor, **same model**:

    ```bash
    ros2 launch gimbal_bringup gimbal.launch.py model:=unet_s_all predictor:=false
    ```

- [ ] Gimbal Pi, another terminal: `ros2 node list` shows **one** `/predictor`. `ros2 topic hz /gimbal/prediction` shows 1 / period (20 Hz at 0.05 s) while a command source runs, and `ros2 topic echo /gimbal/prediction --field inference_time` stays below the period.
- [ ] Robot Pi terminal: no repeating `inference took ... longer than the predictor period`, `no context` or `IMU A sample period` warnings.
- [ ] Gimbal Pi: `top` shows no `predictor_node` process; with vision running, the CPU load is now below 100 % per core and `vcgencmd get_throttled` is `0x0`.
- [ ] Short drive with `ros2 run base_teleop keyboard`, gimbal in `prediction_assisted` (`ros2 param set /gimbal_control mode prediction_assisted`): turning left makes `ros2 topic echo /gimbal/prediction --field initial_state.angular.z` positive, as in TESTING.md section 3.5.

## Going back

Stop the robot Pi launch (Ctrl-C) and start `gimbal.launch.py` on the gimbal Pi without `predictor:=false`. The packages can stay installed on the robot Pi; they do nothing unless launched.

## After changing the repo

Every change to `gimbal_interfaces`, `gimbal_predictor`, a model, or `gimbal.yaml` must be copied (section 2 rsync) and rebuilt on **both** Pis.

## Results

Write down the Pi model, `nproc`, the chosen `threads` / `cpus` / `period` / `samples`, the benchmark p95 and the temperature after 5 minutes, and add them to ARCHITECTURE.md §5 (T3, T8).

2026-12-09 (robot Pi, 1.8 GHz, no fan), `unet_m_all`:

| threads | M | median | p95 | max (ms) |
|---|---|---|---|---|
| 1 | 4 | 23.6 | 28.2 | 28.4 |
| 1 | 8 | 40.5 | 44.3 | 44.3 |
| 2 | 4 | 20.9 | 24.6 | 26.0 |
| 2 | 8 | 33.9 | 38.5 | 38.6 |

Sustained, 1 thread, M = 8, `taskset -c 2,3 nice -n 10`, stopped after 2.7 of 5 min: median 38–42 ms without creep, max 42–62 ms, clock 1800 MHz throughout, temperature 67.7 → 77.9 °C and still rising about 1 °C per 20–30 s. At 50 ms the real predictor uses about 84 % of a core, nearly the same heat. Not yet checked under load: `/commands/velocity` rate and the stop tests. Open: cooling for the robot Pi, or `period:=0.1` / `samples:=4`, then repeat the full 5 minutes.

**In the node, `unet_m_all` does not fit** (2026-12-09, `threads:=1 cpus:=2,3`): inference 50–66 ms (warnings `inference took ... longer than the predictor period`) instead of the 42 ms of the benchmark, which runs without ROS; the input thread fell behind, so IMU A was queued 100–200 ms behind the commands (`no context: IMU A lags the newest command by 0.1–0.2 s`); about 9 predictions/s. Hence `unet_s_all` (0.45× the compute of `unet_m_all` on the laptop, same accuracy at T_a = 50 ms, models/README.md). With `cpus:=3` alone the input thread also dropped `/base_command` messages (`command gap`). To do: the benchmark and sustained test above with `unet_s_all`, with a fan.
