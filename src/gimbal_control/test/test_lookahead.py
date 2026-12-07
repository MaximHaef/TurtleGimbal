import numpy as np
import pytest

from gimbal_control.lookahead import Lookahead
from gimbal_control.proposal_weighting import log_weight_history, weighted_mean

SIGMA2 = np.full(3, 1e-6)


def make(rng, m=6, f=10, t_k=100.0, dt=0.01, p0=1e-3, p1=0.0):
    c = rng.normal(size=(m, f, 3))
    return Lookahead(t_k, dt, c, SIGMA2, p0, p1), c


def test_without_gyro_the_mean_is_the_plain_mean_and_interpolates_between_steps():
    la, c = make(np.random.default_rng(0))
    mean = c.mean(axis=0)
    np.testing.assert_allclose(la.mean_at(100.0 + 3 * 0.01), mean[2])          # step 3
    np.testing.assert_allclose(la.mean_at(100.0 + 3.25 * 0.01), 0.75 * mean[2] + 0.25 * mean[3])
    np.testing.assert_allclose(la.mean_at(100.0 + 10 * 0.01), mean[9])         # step F
    assert la.effective_sample_size() == pytest.approx(6.0)


def test_before_step_one_is_step_one_and_after_the_horizon_is_none():
    la, c = make(np.random.default_rng(1))
    np.testing.assert_allclose(la.mean_at(99.0), c.mean(axis=0)[0])
    np.testing.assert_allclose(la.mean_at(100.005), c.mean(axis=0)[0])
    assert la.end == pytest.approx(100.1)
    assert la.mean_at(100.1 + 1e-6) is None


def test_gyro_samples_match_the_batch_weighting_of_eq8():
    rng = np.random.default_rng(2)
    la, c = make(rng)
    meas = c[4, :4] + rng.normal(scale=1e-3, size=(4, 3))         # candidate 4 is the truth
    for j in range(1, 5):                                           # sample stamps jitter by < dt/2
        assert la.add_gyro(100.0 + j * 0.01 + rng.uniform(-0.004, 0.004), meas[j - 1])
    hist = log_weight_history(c[None], meas[None], SIGMA2, 1e-3, 0.0)
    np.testing.assert_allclose(la.log_w, hist[0, -1], atol=1e-9)
    np.testing.assert_allclose(la.mean_at(100.07), weighted_mean(hist[:, -1], c[None])[0, 6])
    assert np.argmax(la.log_w) == 4
    assert la.step == 4


def test_each_step_is_used_once_and_samples_outside_the_horizon_are_ignored():
    la, c = make(np.random.default_rng(3))
    assert not la.add_gyro(100.0, np.zeros(3))          # step 0: no candidate there
    assert la.add_gyro(100.02, np.zeros(3))
    w = la.log_w.copy()
    assert not la.add_gyro(100.021, np.ones(3))         # same step again
    assert not la.add_gyro(100.011, np.ones(3))         # an older step
    assert not la.add_gyro(100.2, np.ones(3))           # after step F
    np.testing.assert_array_equal(la.log_w, w)


def test_rejects_bad_candidates():
    with pytest.raises(ValueError):
        Lookahead(0.0, 0.01, np.zeros((4, 3)), SIGMA2, 1e-3, 0.0)
    with pytest.raises(ValueError):
        Lookahead(0.0, 0.0, np.zeros((2, 4, 3)), SIGMA2, 1e-3, 0.0)
    with pytest.raises(ValueError):
        Lookahead(0.0, 0.01, np.full((2, 4, 3), np.nan), SIGMA2, 1e-3, 0.0)
