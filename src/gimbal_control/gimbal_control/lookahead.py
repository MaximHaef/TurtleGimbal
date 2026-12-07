"""The newest prediction in the control loop: weights (eq. 8) and weighted mean at any time (eq. 9).

Pure numpy, no ROS. One `Lookahead` holds the M candidate trajectories of one prediction made at
t_k (`/gimbal/prediction`, step j = 1..F at t_k + j*dt, base frame B) and their log weights.

- `add_gyro(t, omega_B)`: eq. (8) with an IMU A gyro sample. The sample counts for the step nearest
  to its stamp, each step at most once (a later sample for the same step is ignored).
- `mean_at(t)`: the weighted mean (eq. 9) at time t, linear between the steps. Before step 1 it is
  step 1 (the candidates have no step 0); after step F it is None: the horizon no longer covers t.

The stamps t_k (robot Pi) and t (gimbal Pi) are compared directly, as in the predictor's context,
so the two Pis must be synced (chrony, ARCHITECTURE.md T5).
"""
import math

import numpy as np

from gimbal_control.proposal_weighting import update_log_weights


class Lookahead:

    def __init__(self, t_k, dt, candidates, sigma_gyr2, p0, p1):
        """t_k: stamp of the prediction [s]; dt: step [s]; candidates: (M, F, 3) [rad/s] in B;
        sigma_gyr2: per-axis gyro noise variance [(rad/s)^2]; p0, p1: eq. (8) [(rad/s)^2]."""
        c = np.asarray(candidates, dtype=float)
        if c.ndim != 3 or c.shape[2] != 3 or c.shape[0] < 1 or c.shape[1] < 1:
            raise ValueError(f'candidates must be (M, F, 3), got {c.shape}')
        if dt <= 0:
            raise ValueError('dt must be > 0')
        if not np.all(np.isfinite(c)):
            raise ValueError('non-finite candidates')
        self.t_k, self.dt, self.candidates = float(t_k), float(dt), c
        self.sigma_gyr2, self.p0, self.p1 = np.asarray(sigma_gyr2, dtype=float), p0, p1
        m = c.shape[0]
        self.log_w = np.full(m, -np.log(m))
        self.step = 0                      # newest step that has been weighted with a gyro sample
        self._mean = c.mean(axis=0)        # (F, 3), eq. (9) with the current weights
        self._flat = c.reshape(m, -1)
        self._ess = float(m)

    @property
    def num_samples(self):
        return self.candidates.shape[0]

    @property
    def horizon(self):
        return self.candidates.shape[1]

    @property
    def end(self):
        """Time of the last predicted step, t_k + F*dt."""
        return self.t_k + self.horizon * self.dt

    def add_gyro(self, t, omega_B):
        """Update the weights with one gyro sample (rad/s, frame B) stamped t. True if it was used."""
        j = int(round((t - self.t_k) / self.dt))
        if j <= self.step or j > self.horizon:
            return False
        self.log_w = update_log_weights(self.log_w, np.asarray(omega_B, dtype=float),
                                        self.candidates[:, j - 1], j, self.sigma_gyr2, self.p0, self.p1)
        self.step = j
        w = np.exp(self.log_w)
        self._mean = (w @ self._flat).reshape(self.horizon, 3)
        self._ess = float(1.0 / np.dot(w, w))
        return True

    def mean_at(self, t):
        """Weighted mean (3,) at time t [rad/s, frame B], or None after the last step."""
        f = self.horizon
        s = (t - self.t_k) / self.dt
        if s > f + 1e-9:
            return None
        if f == 1 or s <= 1.0:
            return self._mean[0].copy()
        i0 = min(int(math.floor(s)), f - 1)                   # 1-based step at or below s
        frac = min(s, float(f)) - i0
        return (1.0 - frac) * self._mean[i0 - 1] + frac * self._mean[i0]

    def effective_sample_size(self):
        """1 / sum(w^2), between 1 and M (cached at each weight update)."""
        return self._ess
