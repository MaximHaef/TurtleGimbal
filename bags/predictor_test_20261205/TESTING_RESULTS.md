# Predictor models: lab test results (2026-12-05)

Results of [src/gimbal_predictor/TESTING.md](../../src/gimbal_predictor/TESTING.md) on the gimbal Pi, branch `predictor-onnx-models` at a9776e2. All four sections done. Operator: Tanya.

Setup: Raspberry Pi 4 (4 cores, 1800 MHz), case and fan as on the robot. IMU A at 100 Hz (`report_interval: 0.01`). Kobuki battery 14.1 V (31 %) at the start; it ran flat during the last recording (see section 4).

## 1. Install and build

Done: onnxruntime installed with numpy < 2, the 5 packages built, models listed, `colcon test` for gimbal_predictor passed (18 tests, 0 errors, 0 failures).

## 2. Benchmark on the Pi

All other ROS nodes stopped. Step 2, `taskset -c 1-3`:

| Model | Threads | M | Median (ms) | p95 (ms) |
| --- | --- | --- | --- | --- |
| unet_m | 1 | 8 | 36.0 | 36.2 |
| unet_m | 2 | 8 | 30.7 | 31.1 |
| unet_m | 3 | 8 | 30.2 | 30.3 |
| unet_m | 2 | 4 | 18.7 | 19.8 |
| unet_s | 2 | 8 | 19.0 | 20.9 |
| unet_s | 2 | 16 | 29.4 | 29.6 |
| unet_mse | 1 | 1 | 9.8 | 9.9 |

All within the 70 ms limit, including unet_m at M = 8 (p95 31 ms with 2 threads). unet_m at M = 16 is 53–66 ms. Full output in `bench_cores.csv` and `bench_step2.log`.

Heat test (unet_m, 2 threads, M = 8, 300 s): temperature at the end 71.6 °C (max 73.0 °C), median at the start / end 30.3 / 30.4 ms, throttled: not printed (`vcgencmd` missing); the clock stayed at 1800 MHz throughout. Single maxima up to 48 ms, no creep.

## 3. Predictor with live inputs (unet_m, M = 8, period 0.05 s)

1. Link and clocks: `chronyc tracking` Leap status Normal, system time 0.0002 s; `/base_command` and `/odom` 50.0 Hz; robot Pi `/odom` stamps agree with the gimbal Pi clock.
2. `imu_node`: 100.4 Hz, 0 read errors.
3. Predictor started: `model 'unet_m' (unet, flow, N 4, M 8)`.
4. Standing still: `/gimbal/prediction` 20.1 Hz, `inference_time` 33–37 ms. No repeating warnings; single `inference took 52–104 ms` warnings, each followed by one `no context: newest IMU A sample more than 0.03 s before t_k`, at the moments other `ros2` CLI commands were started on the Pi.
5. Driving with the keyboard (log `pred_logs/drive2_pred.csv`):

| Motion | Command w (rad/s) | `initial_state.angular.z`, median (rad/s) |
| --- | --- | --- |
| Turn left in place | +0.8 | **+0.565** |
| Turn right in place | −0.8 | **−0.657** |
| Standing | 0 | 0.000 |

Signs correct, magnitude about two thirds of the command as expected. While driving: 19.5 Hz, inference median 39 ms, p95 50 ms, max 168 ms. Gaps in `/gimbal/prediction` occur in bursts while standing (when the keyboard node and SSH sessions were started), not while driving.
6. Stopped in order.

## 4. Compare models and record a bag

Same keyboard pattern each time (forward, back, left, right, forward+left, forward+right, repeated once). `imu_node` kept running between the models. Numbers from the bags; "while driving" is the interval between the first and last non-zero `/base_command`.

| Model | /gimbal/prediction rate (Hz) | Typical inference_time (ms) | Warnings seen | Bag folder |
| --- | --- | --- | --- | --- |
| unet_m | 19.2 overall, 19.6 while driving | median 41.5, p95 49.1, max 149 | `inference took … ms` ×23; `no context: IMU A gap > 0.03 s` ×2; `newest IMU A sample more than 0.03 s` ×1; start-up warnings | `pred_unet_m_20261205_2041` (145 s) |
| unet_s | 19.8 overall, 20.0 while driving | median 23.5, p95 30.7, max 79 | `newest IMU A sample more than 0.03 s` ×4; `inference took … ms` ×3 | `pred_unet_s_20261205_2043` (128 s) |
| unet_mse | 19.8 overall, 20.0 while driving | median 13.7, p95 19.5, max 92 | `newest IMU A sample more than 0.03 s` ×4; `inference took … ms` ×3; start-up warnings | `pred_unet_mse_20261205_2046` (98 s) |
| none | – (`/gimbal/physical_prediction` 20.0 Hz, no gap > 75 ms) | – | start-up warnings only | `pred_none_20261205_2048` (172 s) |

Notes:

- unet_m runs at about 41 ms in the live node, against 30 ms in the benchmark: the node shares the cores with `imu_node`, the recorder and the DDS traffic. It mostly fits in 50 ms, but 23 cycles in 145 s went over, and the longest gap in `/gimbal/prediction` was 345 ms. unet_s and unet_mse keep a clear margin.
- The `newest IMU A sample more than 0.03 s before t_k` warnings come singly, mostly right after a slow inference; no repeating `no context` warnings. IMU A max gap in the bags: 22–38 ms.
- `pred_none`: the Kobuki battery ran flat during this recording and the gimbal Pi lost power at 20:51, so the bag was not closed. It was recovered with `ros2 bag reindex` (original in `pred_logs/pred_none_backup.mcap` on the Pi); 172 s, the drive (21.8–65.4 s) is complete.
- The `unet_mse` drive is a bit shorter (59 s of non-zero commands) than the others (62–87 s).

## Files

- `bench_all.csv`, `bench_cores.csv`, `bench_step1.log`, `bench_step2.log`, `bench_step3.log`
- `bags/pred_unet_m_20261205_2041`, `bags/pred_unet_s_20261205_2043`, `bags/pred_unet_mse_20261205_2046`, `bags/pred_none_20261205_2048`
- `pred_logs/`: predictor, `imu_node` and recorder output per run (`predictor_unet_m_live.log` is section 3), and `drive2_pred.csv` / `drive2_cmd.csv` from section 3.5
