# Paper experiments

Evaluation for the paper. One folder per experiment, each with a README (question, setup, results, limits), the scripts that make its tables and figures, and, where it uses result files from `runs/` (not in Git), copies of them in `raw/`.

| Folder | Question | Status |
|---|---|---|
| [model_comparison/](model_comparison/) | Flow U-Net M / S at M = 8, 16, 32 vs the MSE U-Net L and the LSTM of Lu et al.: yaw prediction error at T_a = 50 ms on the test runs, with and without the eq. 8 weighting, vs inference time on the gimbal Pi | Offline results done; one seed; replays at stride 10 should be redone at stride 1 |
| [multimodality/](multimodality/) | Example and statistics: after command steps the MSE network averages over the uncertain transient timing, eq. 8 picks the right candidates | Done (figure + statistics) |
| [gaussian_baseline/](gaussian_baseline/) | Is the multimodality real? Flow + eq. 8 vs a Gaussian over the horizon conditioned on the same gyro samples (Kalman update): A fitted to the 256 flow samples, B a trained MSE mean + low-rank covariance; stride 1, bootstrap intervals | Done. A beats eq. 8 by 1–2 mrad/s (also after steps and on bimodal origins); B is only 1 mrad/s better than the MSE U-Net |
