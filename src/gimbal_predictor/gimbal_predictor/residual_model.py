"""Exported residual networks (eq. 7) in ONNX Runtime, without ROS.

A model is a folder written by tools/flow_predictor/export_onnx.py:

    model.onnx   flow:          (context (B, d_c), noise (B, M, F, 3)) -> residual (B, M, F, 3)
                 deterministic: context (B, d_c) -> residual (B, 1, F, 3)
    model.yaml   training settings (window, R_BA, tau, N, ...), see models/README.md

Normalization and the N Euler steps are inside the graph; inputs and outputs
are in physical units (m/s, rad/s).
"""
from pathlib import Path

import numpy as np
import yaml

from gimbal_predictor.context import ContextSpec

MODEL_FILE, META_FILE = 'model.onnx', 'model.yaml'


def list_models(models_dir):
    """Names of the model folders in models_dir."""
    d = Path(models_dir)
    if not d.is_dir():
        return []
    return sorted(p.name for p in d.iterdir() if (p / MODEL_FILE).is_file() and (p / META_FILE).is_file())


def find_model(selection, models_dir):
    """Folder of a model: a name in models_dir, or a path to a folder (contains '/')."""
    path = Path(selection).expanduser() if '/' in selection else Path(models_dir) / selection
    if not ((path / MODEL_FILE).is_file() and (path / META_FILE).is_file()):
        raise FileNotFoundError(f'no model {selection!r} ({path} needs {MODEL_FILE} and {META_FILE}); '
                                f'available in {models_dir}: {list_models(models_dir) or "none"}')
    return path


class ResidualModel:
    """One exported network. `sample` returns residuals in rad/s."""

    def __init__(self, directory, threads=1):
        import onnxruntime as ort   # here, so the rest of the package works without it

        self.directory = Path(directory)
        with open(self.directory / META_FILE) as f:
            self.meta = yaml.safe_load(f)
        w = self.meta['window']
        self.name = self.meta['name']
        self.deterministic = self.meta['objective'] == 'mse'
        self.dt, self.horizon = float(w['dt']), int(w['horizon'])
        self.tau_v, self.tau_omega = float(w['tau_v']), float(w['tau_omega'])
        self.spec = ContextSpec.from_window(w)
        self.R_BA = np.array(self.meta['R_BA'], dtype=float)
        self.R_BA_source = 'model.yaml'
        self.imu_period = float(self.meta['imu_period'])

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(self.directory / MODEL_FILE), opts,
                                            providers=['CPUExecutionProvider'])
        inputs = {i.name: i.shape for i in self.session.get_inputs()}
        expected = {'context'} if self.deterministic else {'context', 'noise'}
        if set(inputs) != expected:
            raise ValueError(f'{self.directory}: graph inputs {sorted(inputs)}, expected {sorted(expected)}')
        if inputs['context'][1] != self.spec.context_dim:
            raise ValueError(f'{self.directory}: graph context size {inputs["context"][1]}, '
                             f'model.yaml gives {self.spec.context_dim}')

    def use_mounting_file(self, path):
        """Replace R_BA by the one in a YAML file of imu_mounting.py (key R_BA), e.g. after remounting IMU A."""
        with open(path) as f:
            R = np.array(yaml.safe_load(f)['R_BA'], dtype=float)
        if R.shape != (3, 3) or not np.allclose(R @ R.T, np.eye(3), atol=1e-3) or np.linalg.det(R) < 0:
            raise ValueError(f'{path}: R_BA is not a rotation matrix')
        self.R_BA, self.R_BA_source = R, str(path)

    def sample(self, context, noise=None):
        """Residual trajectories (M, F, 3) [rad/s] for one context (d_c,).

        noise: (M, F, 3) standard normal, required for a flow model, ignored
        (M = 1) for a deterministic one.
        """
        feeds = {'context': np.asarray(context, dtype=np.float32)[None]}
        if not self.deterministic:
            if noise is None:
                raise ValueError('a flow model needs noise (M, F, 3)')
            feeds['noise'] = np.asarray(noise, dtype=np.float32)[None]
        return self.session.run(None, feeds)[0][0].astype(float)
