import numpy as np

from gimbal_control.proposal_weighting import (
    effective_sample_size, log_normalize, log_weight_history, update_log_weights, weighted_mean)

SIGMA2 = np.full(3, 1e-6)


def proposals(rng, b=4, m=8, f=10, d=6):
    return rng.normal(size=(b, m, f, d))


def test_no_measurement_gives_the_plain_mean():
    rng = np.random.default_rng(0)
    x = proposals(rng)
    hist = log_weight_history(x[..., :3], np.zeros((4, 0, 3)), SIGMA2, 1e-3, 1e-4)
    assert hist.shape == (4, 1, 8)
    np.testing.assert_allclose(weighted_mean(hist[:, 0], x), x.mean(axis=1))


def test_selects_the_proposal_that_matches_the_gyro():
    rng = np.random.default_rng(1)
    x = proposals(rng, b=1, m=5)
    meas = x[0, 3, :4, :3] + rng.normal(scale=1e-3, size=(4, 3))    # proposal 3 is the truth
    hist = log_weight_history(x[..., :3], meas[None], SIGMA2, 1e-4, 0.0)
    assert np.argmax(hist[0, -1]) == 3
    assert np.exp(hist[0, -1, 3]) > 0.99
    np.testing.assert_allclose(weighted_mean(hist[:, -1], x)[0], x[0, 3], atol=1e-6)


def test_history_matches_single_steps_and_stays_normalized():
    rng = np.random.default_rng(2)
    x = proposals(rng)
    meas = rng.normal(size=(4, 6, 3))
    hist = log_weight_history(x[..., :3], meas, SIGMA2, 1e-2, 1e-3)
    log_w = np.full((4, 8), -np.log(8))
    for j in range(1, 7):
        log_w = update_log_weights(log_w, meas[:, j - 1], x[:, :, j - 1, :3], j, SIGMA2, 1e-2, 1e-3)
        np.testing.assert_allclose(hist[:, j], log_w)
    np.testing.assert_allclose(np.exp(hist).sum(-1), 1.0)


def test_huge_innovations_do_not_underflow():
    x = np.zeros((1, 3, 2, 3))
    x[0, 1] += 100.0
    hist = log_weight_history(x, np.full((1, 2, 3), 1e3), SIGMA2, 0.0, 0.0)
    assert np.all(np.isfinite(hist))
    assert np.exp(hist[0, -1, 1]) > 0.999


def test_larger_p_keeps_the_weights_flatter():
    rng = np.random.default_rng(3)
    x = proposals(rng, b=16)
    meas = rng.normal(size=(16, 5, 3))
    sharp = log_weight_history(x[..., :3], meas, SIGMA2, 1e-2, 0.0)[:, -1]
    flat = log_weight_history(x[..., :3], meas, SIGMA2, 1.0, 0.1)[:, -1]
    assert np.all(effective_sample_size(flat) > effective_sample_size(sharp))


def test_log_normalize():
    w = np.exp(log_normalize(np.array([[-1000.0, -1001.0], [3.0, 3.0]])))
    np.testing.assert_allclose(w.sum(-1), 1.0)
    np.testing.assert_allclose(w[1], [0.5, 0.5])
