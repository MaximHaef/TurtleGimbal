"""Proposal weighting with the IMU A gyro and the weighted mean (paper eqs. 8, 9).

Pure numpy, no ROS: used by the control node and by the offline replay
(tools/flow_predictor/replay_weighting.py).

Step j = 1..F of a prediction made at t_k is the time t_k + j*dt. The gyro
measurement of step j is compared with the predicted angular velocity of every
proposal m at the same step:

    log w_j^(m) = log w_{j-1}^(m) - 1/2 nu^T (Sigma_gyr + P_j)^-1 nu,
    nu = omega_gyr_j - omega_hat_j^(m),   P_j = (p0 + j p1) I_3,   w_0^(m) = 1/M

Sigma_gyr is taken as diagonal (per-axis variances). All arrays may carry
leading batch dimensions (...).
"""
import numpy as np


def log_normalize(log_w):
    """Shift log weights (..., M) so that the weights sum to one."""
    top = np.max(log_w, axis=-1, keepdims=True)
    return log_w - (top + np.log(np.sum(np.exp(log_w - top), axis=-1, keepdims=True)))


def step_variance(j, sigma_gyr2, p0, p1):
    """Diagonal of Sigma_gyr + P_j, (3,). sigma_gyr2: per-axis gyro noise variances [(rad/s)^2]."""
    return np.asarray(sigma_gyr2, dtype=float) + (p0 + j * p1)


def update_log_weights(log_w, omega_meas, omega_pred, j, sigma_gyr2, p0, p1):
    """One step of eq. (8).

    log_w:      (..., M) normalized log weights after step j - 1
    omega_meas: (..., 3) IMU A gyro at step j, base frame
    omega_pred: (..., M, 3) predicted angular velocity of each proposal at step j
    returns     (..., M) normalized log weights after step j
    """
    nu = np.asarray(omega_meas)[..., None, :] - omega_pred
    var = step_variance(j, sigma_gyr2, p0, p1)
    return log_normalize(log_w - 0.5 * np.sum(nu * nu / var, axis=-1))


def log_weight_history(omega_pred, omega_meas, sigma_gyr2, p0, p1):
    """Log weights after 0, 1, ..., n measurements.

    omega_pred: (..., M, F, 3) predicted angular velocity of each proposal, steps 1..F
    omega_meas: (..., n, 3) gyro at steps 1..n, n <= F
    returns     (..., n + 1, M); entry 0 is uniform
    """
    m, n = omega_pred.shape[-3], omega_meas.shape[-2]
    if n > omega_pred.shape[-2]:
        raise ValueError(f'{n} measurements but only {omega_pred.shape[-2]} predicted steps')
    log_w = np.full(omega_pred.shape[:-3] + (m,), -np.log(m))
    out = [log_w]
    for j in range(1, n + 1):
        log_w = update_log_weights(log_w, omega_meas[..., j - 1, :], omega_pred[..., j - 1, :],
                                   j, sigma_gyr2, p0, p1)
        out.append(log_w)
    return np.stack(out, axis=-2)


def weighted_mean(log_w, proposals):
    """Eq. (9): (..., M) log weights, (..., M, F, d) proposals -> (..., F, d)."""
    w = np.exp(log_normalize(log_w))
    return np.einsum('...m,...mfd->...fd', w, proposals)


def effective_sample_size(log_w):
    """1 / sum(w^2), between 1 (one proposal left) and M (uniform)."""
    w = np.exp(log_normalize(log_w))
    return 1.0 / np.sum(w * w, axis=-1)
