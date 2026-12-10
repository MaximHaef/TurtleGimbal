"""LSTM residual predictor after Lu et al., "Physics-Informed and Data-Driven Composite
Disturbance Separation and Predictive Control for Airborne Electro-Optical Gimbals"
(arXiv 2610.34849, Sec. 3.2, eqs. 19, 20, S9). Deterministic: train it with
`train.py --model lstm` (MSE objective, regression.py).

Architecture as in the paper:

    phi_j   = [omega_j (3), u_j (2), v (1)]                        per-step features
    psi_j   = [phi_j, phi_{j-1}, ..., phi_{j-frames+1}]           stacked frames, eq. (19), frames = 4
    h_j     = LSTM(psi_j, h_{j-1})                                 standard gates, eq. (S9)
    R_raw   = g W_out / ||W_out||_2 h + b_out                      spectrally normalized output, eq. (S9)
    R_hat   = magnitude and rate projection of R_raw               eq. (20), eval mode only

Applied to this problem (Paper_changes.md does not cover it, it is a baseline):

- The paper's phi_k holds the gimbal joint angles and rates, the previous torque and
  sin/cos of the angles. Here the state is the IMU A gyro omega in B, the input is the
  base command u = (v_cmd, omega_z,cmd), and the odometry speed v at t_k is
  repeated at every step (it is known only at t_k). There are no angles, so no sin/cos.
- The paper runs the LSTM over the whole trajectory with a persistent hidden state.
  Here it runs over the H IMU samples of one context, from a zero state, so the node
  stays stateless. The first frames - 1 samples only fill the first stacked frame.
- The paper's output is the current disturbance (2 values) or its change over the
  input delay. Here it is the whole residual trajectory, F x 3 values, from the last
  hidden state. The paper's lead-correction structure (linear extrapolation + learned
  residual, eq. 25) corresponds to the physical rollout + learned residual.
- Output gain g. With ||W_bar||_2 = 1 and |h_i| < 1, the paper's output layer gives
  ||R_raw - b_out||_2 < sqrt(hidden). That is loose for 2 outputs but binds for the
  F x 3 = 60 values of a trajectory: with hidden 128, 10 % of the training windows
  (floor + chopsticks) have a normalized residual trajectory norm above sqrt(128),
  mostly the transients after command steps. A fixed gain g keeps the output bounded
  (||R_raw - b_out|| < g sqrt(hidden)): out_gain 'auto' sets it once from the
  training residuals to max(1, max ||R|| / sqrt(hidden)); out_gain 1.0 is the paper.
- Eq. (20) limits the change between control steps. Here the rate limit acts between
  neighbouring horizon steps; step 1 is only saturated. The bounds come from the
  training residuals (`set_output_bounds`), with a margin.

The context is the flat vector of dataset.make_windows / gimbal_predictor.context
(last L commands, v, last H gyro samples, normalized per feature by the head), so
the predictor node needs no change. The command held at IMU step j is found by
assuming that both histories end at t_k and span the same time (H = 30 at 100 Hz
and L = 15 at 50 Hz: 0.3 s each); the error is at most one IMU sample.
"""
import warnings
from typing import Optional, Union

import torch
import torch.nn.functional as Fn
from torch import nn

from layers import VelocityNet

FRAME_DIM = 6       # omega (3), u (2), v (1)


def command_index(history: int, cmd_history: int) -> torch.Tensor:
    """(H,) index of the command held at each IMU sample, both windows ending at t_k."""
    j = torch.arange(history)
    back = torch.div((history - 1 - j) * cmd_history, history, rounding_mode='floor')
    return (cmd_history - 1 - back).clamp(min=0)


class LSTMNet(VelocityNet):
    """
    horizon:      F
    dim:          d_r (3)
    context_dim:  d_c = 2L + 1 + 3H (checked)
    history:      H, IMU A samples in the context
    cmd_history:  L, commands in the context
    hidden:       LSTM hidden size (the paper does not give it)
    layers:       stacked LSTM layers (the paper uses one)
    frames:       frames stacked per step, eq. (19) (the paper uses 4)
    bound_margin: margin of the eq. (20) bounds over the training maximum; None: no projection
    out_gain:     g of the output layer; 'auto': from the training residuals (set_output_bounds), 1.0: paper
    dropout:      on the last hidden state (and between LSTM layers)

    The network is deterministic: forward ignores z and tau, so it only works under
    the MSE objective (regression.Regression), which calls it with z = 0, tau = 0.
    """

    def __init__(self, horizon: int, dim: int, context_dim: int, history: int, cmd_history: int,
                 hidden: int = 128, layers: int = 1, frames: int = 4,
                 bound_margin: Optional[float] = 0.25, out_gain: Union[float, str] = 'auto',
                 dropout: float = 0.0):
        super().__init__()
        if context_dim != 2 * cmd_history + 1 + 3 * history:
            raise ValueError(f'context_dim {context_dim} != 2 L + 1 + 3 H with L {cmd_history}, H {history}')
        if not 1 <= frames <= history:
            raise ValueError(f'frames {frames} must be in 1..H ({history})')
        if dim != 3:
            raise ValueError('the per-step features assume d_r = 3 (IMU A gyro)')
        self.horizon, self.dim, self.context_dim = horizon, dim, context_dim
        self.history, self.cmd_history, self.frames = history, cmd_history, frames
        if out_gain != 'auto' and not float(out_gain) > 0:
            raise ValueError(f"out_gain must be 'auto' or > 0, not {out_gain!r}")
        self.bound_margin, self.auto_gain, self.hidden = bound_margin, out_gain == 'auto', hidden
        self.register_buffer('cmd_index', command_index(history, cmd_history), persistent=False)

        self.lstm = nn.LSTM(FRAME_DIM * frames, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        # W_out is used as W_out / ||W_out||_2, so its scale at initialization does not matter
        self.out_weight = nn.Parameter(torch.empty(horizon * dim, hidden))
        self.out_bias = nn.Parameter(torch.zeros(horizon * dim))
        nn.init.xavier_uniform_(self.out_weight)
        self.register_buffer('out_gain', torch.tensor(1.0 if out_gain == 'auto' else float(out_gain)))
        # eq. (20) bounds in normalized residual units, per channel; inf = not set
        self.register_buffer('bound_mag', torch.full((dim,), float('inf')))
        self.register_buffer('bound_rate', torch.full((dim,), float('inf')))

    # ---- features -----------------------------------------------------------

    def sequence(self, context: torch.Tensor) -> torch.Tensor:
        """Stacked frames psi_j, (B, H - frames + 1, 6 frames), oldest first."""
        b, L, H = context.shape[0], self.cmd_history, self.history
        u = context[:, :2 * L].reshape(b, L, 2)[:, self.cmd_index]            # (B, H, 2)
        v = context[:, 2 * L:2 * L + 1, None].expand(b, H, 1)                # (B, H, 1)
        omega = context[:, 2 * L + 1:].reshape(b, H, 3)                       # (B, H, 3)
        phi = torch.cat([omega, u, v], dim=-1)                               # (B, H, 6)
        n = H - self.frames + 1
        return torch.cat([phi[:, self.frames - 1 - i:self.frames - 1 - i + n] for i in range(self.frames)], dim=-1)

    # ---- output -------------------------------------------------------------

    def output_matrix(self) -> torch.Tensor:
        """g W_out / ||W_out||_2 (spectral norm g)."""
        w = self.out_weight
        if torch.onnx.is_in_onnx_export():
            # the ONNX graph has no SVD: the norm of the trained weight becomes a constant
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                return self.out_gain * w / float(torch.linalg.matrix_norm(w.detach(), ord=2))
        return self.out_gain * w / torch.linalg.matrix_norm(w, ord=2)

    @torch.no_grad()
    def set_output_bounds(self, residuals: torch.Tensor) -> None:
        """Output gain and eq. (20) bounds from normalized training residuals (N, F, d_r). Call before training.

        Gain ('auto'): max(1, max ||R||_2 / sqrt(hidden)) over the windows.
        Magnitude: (1 + margin) max |R|; rate: (1 + margin) max |R_j - R_{j-1}|, per channel.
        """
        if self.auto_gain:
            norm = residuals.flatten(1).norm(dim=1).max().item()
            self.out_gain.fill_(max(1.0, norm / self.hidden ** 0.5))
        if self.bound_margin is None:
            return
        scale = 1.0 + self.bound_margin
        self.bound_mag.copy_(scale * residuals.abs().amax(dim=(0, 1)))
        if residuals.shape[1] > 1:
            self.bound_rate.copy_(scale * residuals.diff(dim=1).abs().amax(dim=(0, 1)))

    def project(self, y: torch.Tensor) -> torch.Tensor:
        """Eq. (20) along the horizon: saturate, then limit the step to the previous step."""
        y = torch.maximum(torch.minimum(y, self.bound_mag), -self.bound_mag)
        out = [y[:, 0]]
        for j in range(1, self.horizon):
            prev = out[-1]
            out.append(torch.maximum(torch.minimum(y[:, j], prev + self.bound_rate), prev - self.bound_rate))
        return torch.stack(out, dim=1)

    # ---- VelocityNet interface ----------------------------------------------

    def encode_context(self, context: torch.Tensor) -> torch.Tensor:
        """Last hidden state h (B, hidden), |h| < 1 element-wise."""
        out, _ = self.lstm(self.sequence(context))
        return out[:, -1]

    def forward(self, z: torch.Tensor, tau: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Residual (B, F, d_r), normalized units. z and tau are ignored (deterministic network)."""
        y = Fn.linear(self.drop(cond), self.output_matrix(), self.out_bias).view(-1, self.horizon, self.dim)
        return y if self.training else self.project(y)
