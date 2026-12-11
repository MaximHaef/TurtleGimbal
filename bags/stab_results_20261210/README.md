# Stabilization A/B results (2026-12-10)

A = `feedback_only`, B = `prediction_assisted` (K = 0). Image feedback (vision_gain 0.2) on in both groups; predictor `unet_s_all` on the robot Pi (`threads:=1 cpus:=2,3`).

Runs: series 2 (`stab_ab2`, mixed motion, 3 A/B pairs) and the video series (`video_rot`, `video_arc`, `video_line`, `video_rand`, 1 A/B pair each). Series 1 is not included; where a run was repeated, only the latest is kept (14 runs).

## Contents

| Folder | Contents |
|---|---|
| `figures/` | fig1–fig7 and per-series error time series |
| `tables/` | `runs.csv`, `series.csv`, `motion.csv`, `tag_lost_vs_camera_rate.csv` |
| `experiments/<series>/<run>/` | `meta.yaml`, `gimbal.yaml`, sequence, logs, `analysis/` (`tag.csv`, `control.csv`, `summary.json`, `error.png`) |

The rosbags (`.mcap`, ~640 MB; the video series include the annotated camera stream) and the rendered videos (~1.2 GB) are **not** in the repo to stay within the LFS quota. They are kept offline with the full result package.

## Key numbers (A / B)

| Series | RMS error [deg] | Tag lost [%] | Camera yaw rate [deg/s] |
|---|---|---|---|
| Mixed (stab_ab2) | 1.51 / 1.84 | 8.9 / 4.4 | 17.1 / 14.2 |
| Rotation | 1.38 / 1.47 | 6.3 / 2.6 | 16.2 / 12.4 |
| Arc | 2.24 / 2.32 | 14.2 / 10.1 | 22.6 / 18.0 |
| Line | 2.15 / 2.18 | 5.9 / 6.1 | 8.1 / 6.2 |
| Random | 2.15 / 2.19 | 8.2 / 6.9 | 13.8 / 12.5 |

- B lowers camera yaw rate (9–23 %) and the fast jitter part of the yaw error (7/7 pairs), and cuts tag loss during turns by 37–69 % (576 loss episodes in total: A 350, B 226; all with the tag last seen inside the image, i.e. detection failure, not leaving the view).
- B has 1–22 % higher RMS error: the slow (1 s moving average) part of the yaw error is larger in 7/7 pairs, and the roll setpoint drifts up to +12° (A stays within ±3°). Bias correction (K > 0) is the obvious next step.
