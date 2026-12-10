# GP baselines

Gaussian-process predictors of the base angular velocity, evaluated in the replay timing of
`../gaussian_baseline` (same origins, ticks, metrics, eq. 8 gyro conditioning and block bootstrap). Setting `all`:
trained on the all-data training runs, tuned on s4 (per terrain), tested once on s5. Results: `raw/summary.json`,
`raw/summary.log` (copied from `runs/gp_baseline/all/` by `gather.sh`).

| Row (`summary.json`) | Model | Script / stages |
|---|---|---|
| `gp` | physical model + per-axis Matérn residual GP over time, conditioned on the last h gyro samples | `eval_gp.py fit, tune, eval` |
| `gpemp` | best context-free Gaussian prior (empirical mean / covariance of the residual vectors): bound for any kernel over time | `eval_gp.py efit, etune, eeval` |
| `gpcmd` | GP with command and state inputs (13 features, ARD-RBF, matrix-normal over the 60 outputs) | `eval_gp.py cfit, ctune, ceval` |
| `gphew` | GP residual dynamics after Hewing et al., IEEE TCST 28(6), 2020: one-step GP on (ω, v, u, lagged u), eq. 6 as nominal model, eq. (8) Taylor rollout | `eval_hewing.py fit, tune, eval` |

Then `eval_gp.py summary` and `./gather.sh`.

Yaw RMSE [mrad/s], s5, predictor period 50 ms, T_a = 50 ms:

| | Floor | Chopsticks |
|---|---|---|
| Physical | 112.5 | 144.3 |
| `gphew` (Hewing et al.) | 115.5 | 152.3 |
| `gp` (Matérn) | 105.6 | 140.2 |
| `gpcmd` | 98.0 | 131.2 |
| `gpemp` | 97.9 | 129.3 |
| MSE U-Net | 51.1 | 80.6 |
| Flow + eq. 8, M = 16 | 44.3 | 75.2 |

Notes:
- `gphew` is the open-loop prediction (no gyro conditioning, like the physical and MSE rows): s4 tuning chose it on
  both terrains. The eq. (8) linearization is unstable at some origins (Jacobian singular values up to ~10 with the
  ML length scales), so the propagated covariance and the gyro conditioning blow up; this also inflates its
  chopsticks CRPS. Its error tail equals the physical model's: it does not learn the command transients.
- `gpcmd` length scales collapse on the discrete command levels; continuous transient features did not help on s4.
- `floor` setting (floor-only models) is defined in `SETTINGS` but not run.
