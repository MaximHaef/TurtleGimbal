"""The model folders shipped in models/ load and give sane output (needs onnxruntime).

The comparison with PyTorch and with the training context is in
tools/flow_predictor/test_export.py.
"""
from pathlib import Path

import numpy as np
import pytest

from gimbal_predictor.residual_model import ResidualModel, find_model, list_models

pytest.importorskip('onnxruntime')

MODELS = Path(__file__).resolve().parents[1] / 'models'


def test_models_present():
    assert list_models(MODELS), f'no model folders in {MODELS}'


@pytest.mark.parametrize('name', list_models(MODELS))
def test_model_runs(name):
    m = ResidualModel(find_model(name, MODELS), threads=1)
    assert m.name == name
    assert m.dt > 0 and m.horizon >= 1 and m.tau_v > 0 and m.tau_omega > 0
    assert np.allclose(m.R_BA @ m.R_BA.T, np.eye(3), atol=1e-6)
    context = np.zeros(m.spec.context_dim)      # standing still, no command
    noise = np.random.default_rng(0).standard_normal((8, m.horizon, 3))
    out = m.sample(context, noise)
    assert out.shape == ((1 if m.deterministic else 8), m.horizon, 3)
    assert np.all(np.isfinite(out))
    assert np.abs(out).max() < 1.0              # rad/s; standing still needs small residuals
