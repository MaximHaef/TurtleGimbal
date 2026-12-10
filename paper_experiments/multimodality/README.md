# Multimodal transients: MSE averages, eq. 8 picks

**Question:** is there a situation in the data where the future base motion has several possible outcomes, the MSE network predicts their average (which matches none of them), and the flow candidates with the eq. 8 weighting follow the outcome that actually happens?

**Short answer:** yes, right after command steps. The time until the base responds and the depth of the following swing vary from step to step. At a fixed instant during the transient the outcomes are therefore bimodal: the base has either already turned around or not yet. The MSE U-Net predicts an averaged transient that, in the example below, comes about 15 ms too early and is too shallow. The flow candidates spread over the possible timings, and the first gyro samples after t_k show which timing is happening.

![Example: reversal on the floor](fig_multimodal_example.png)

*Floor test run s5, t = 403.84 s: command step from +0.76 to −0.40 rad/s 40 ms before t_k; the base yaw rate swings from +0.7 to −1.0 rad/s. (a) At t_k the 16 flow candidates (U-Net M, N = 4) differ in when and how deep the swing comes; the MSE U-Net (2.4 M, aqua) predicts something like their average. (b) 40 ms later, after 4 IMU A gyro samples (shaded), eq. 8 has put 96 % of the weight (line opacity) on one late, deep candidate. At 40 ms the measured rate is still +0.25 rad/s: eq. 8 predicts +0.22, the plain mean −0.23 and the MSE network −0.14 (both about 15 ms early). At the bottom of the swing: measured −1.02 rad/s, eq. 8 −0.96, MSE −0.85. In the recovery after 90 ms all predictions are early, eq. 8 the least. Yaw RMSE at T_a = 50 ms over this predictor period: MSE 291, plain mean 343, eq. 8 223 mrad/s.*

The example was chosen by the ranking below, not by eye; the next ones are in [examples.csv](examples.csv) and [overview_gimbal_floor_s5.png](overview_gimbal_floor_s5.png) / [overview_chopsticks_random_s5.png](overview_chopsticks_random_s5.png). The best chopsticks example (t = 28.76 s, MSE 283, eq. 8 144 mrad/s) can be drawn with `--plot chopsticks_random_s5 28.76`.

## Statistics behind the example

From [stats.md](stats.md): all origins of the two test runs (stride 2), U-Net M at M = 16 (fits the Pi budget), T_a = 50 ms, predictor period 50 ms, eq. 8 with p0, p1 tuned on s4. Yaw RMSE in mrad/s.

**By time since the last command step.** The first 0.2 s after a step are 9 % (floor) and 15 % (chopsticks) of the origins. There the error is 2–4× higher than in steady driving, the candidates spread about 3× wider, and the flow is 16–20 mrad/s better than the MSE network on the floor (11–17 on the chopsticks), against 4 and 2 mrad/s more than 0.4 s after a step. The weighting adds most in the first 0.1 s after a step: −3.8 % (floor) and −2.6 % (chopsticks) against the plain mean, −0.1 to −0.6 % elsewhere.

| Floor | Share | Spread at T_a | MSE U-Net | Flow, plain mean | Flow, eq. 8 |
|---|---|---|---|---|---|
| 0–0.1 s after a step | 5 % | 55 | 138.4 | 122.8 | 118.2 |
| 0.1–0.2 s | 4 % | 52 | 99.7 | 84.4 | 83.9 |
| 0.2–0.4 s | 8 % | 31 | 59.6 | 52.6 | 52.3 |
| ≥ 0.4 s or no step | 83 % | 18 | 35.4 | 31.8 | 31.7 |

**Bimodal candidate sets.** The yaw candidate trajectories of each origin are split into two clusters (2-means over the 200 ms horizon). "Bimodal": centroid separation ≥ 2 × the spread inside the clusters, smaller cluster ≥ 20 % of the candidates. That holds for only 2 % (floor) and 3 % (chopsticks) of the origins. About 40 % of them lie within 0.2 s after a command step, against 9–15 % of all origins. On them the flow with eq. 8 is 20 % (floor) and 14 % (chopsticks) better than the MSE network, against 12 % and 7 % on the other origins, and the weighting improves the plain mean by 8 % and 3 %, against 1 % elsewhere.

**How to describe it in the paper.** Clearly separated, balanced modes are rare (2–3 % of origins). Most of the uncertainty is a spread in the timing and size of transients, which is bimodal pointwise (at a fixed time during the swing) rather than as two distinct trajectory families. "Timing uncertainty of transients after command steps" is the accurate description; "multimodal" should be qualified that way.

## Method

[find_examples.py](find_examples.py), for every 2nd prediction origin t_k of `gimbal_floor_s5` and `chopsticks_random_s5`:

1. M = 16 candidates of `runs/unet_m_all` (N = 4) and the prediction of `runs/unet_mse_all` (the U-Net L of [../model_comparison/](../model_comparison/)).
2. Eq. 8 weights after n = 0 … 4 IMU A gyro samples (p0, p1 tuned on s4, read from `../model_comparison/raw/replay`). Errors as in `replay_weighting.py`: yaw error at t + T_a, averaged over the 5 controller ticks of one 50 ms predictor period.
3. Per origin: 2-means of the yaw candidate trajectories, time since the last command step (|Δω_z,cmd| > 0.05 rad/s), candidate spread at t_k + T_a.
4. **Ranking of examples** (`rank()`): separation ≥ 1.5, smaller cluster ≥ 20 %, eq. 8 better than the MSE network, at least half of that gain from the weighting (plain mean → eq. 8), > 70 % of the final weight on the cluster the gyro follows. Sorted by the RMSE gain over the MSE network; one example per 0.5 s.

Origins are every 2nd instead of every 10th (the replays of the model comparison), and the candidates use a different noise draw. The "all" rows of stats.md therefore differ from the model comparison (floor eq. 8 44.8 vs 47.9 mrad/s at M = 16); most of that is which origins are used, see the limits in [../model_comparison/](../model_comparison/README.md#limits-and-open-items).

## Reproduce

```bash
python3 paper_experiments/multimodality/find_examples.py                           # stats.md, examples.csv, overview_*.png (~3 min the first time)
python3 paper_experiments/multimodality/find_examples.py --plot gimbal_floor_s5 403.84   # fig_multimodal_example.{pdf,png}
```

Needs `runs/` and `data/` (not in Git). The sampled candidates are cached in `cache/` (gitignored).

## Limits

- One flow model, one seed, one noise draw per origin. The ranked examples are the best of 29 (floor) and 22 (chopsticks) that pass the criteria; the statistics above are what supports the claim, the figure illustrates it.
- In the shown example the measured swing is later than most candidates; eq. 8 selects the latest ones, so the weighted mean is closer but still a few ms early.
