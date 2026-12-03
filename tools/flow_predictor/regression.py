"""Deterministic baseline: the same backbone, trained with MSE on the residual.

The velocity network is called with Z = 0 and tau = 0, so its output depends on the
context only and is the residual prediction itself (normalized units). Architecture,
normalization and parameter count are those of the flow-matching model, so the two
differ only in the training objective.

`sample` returns M identical copies, so evaluate.py scores both kinds the same way:
the RMSE of the mean is the RMSE of the prediction, and the CRPS of a single point
is its mean absolute error.
"""
from typing import Optional

import torch

from flow_matching import FlowMatching


class Regression(FlowMatching):
    def _predict(self, context: torch.Tensor) -> torch.Tensor:
        """Normalized residual (B, F, d_r)."""
        b = context.shape[0]
        z = torch.zeros(b, self.horizon, self.dim, device=context.device, dtype=context.dtype)
        tau = torch.zeros(b, device=context.device, dtype=context.dtype)
        return self.net(z, tau, self.net.encode_context(self._norm_ctx(context)))

    def loss(self, residuals: torch.Tensor, context: torch.Tensor,
             tau: Optional[torch.Tensor] = None, noise: Optional[torch.Tensor] = None,
             reduction: str = "mean") -> torch.Tensor:
        """MSE in normalized units. tau and noise are accepted and ignored."""
        per_sample = (self._predict(context) - self._norm_res(residuals)).pow(2).mean(dim=(1, 2))
        if reduction == "none":
            return per_sample
        if reduction == "mean":
            return per_sample.mean()
        raise ValueError(f"unknown reduction {reduction!r}")

    def predict(self, context: torch.Tensor) -> torch.Tensor:
        """Residual (B, F, d_r), physical units."""
        return self._denorm_res(self._predict(context))

    def sample(self, context: torch.Tensor, num_samples: int, num_steps: int = 0,
               noise: Optional[torch.Tensor] = None, enable_grad: bool = False,
               return_path: bool = False):
        """The prediction repeated M times, (B, M, F, d_r). num_steps and noise are ignored."""
        if return_path:
            raise ValueError("a regression model has no flow path")
        with torch.set_grad_enabled(enable_grad):
            out = self.predict(context)
        return out[:, None].expand(-1, num_samples, -1, -1)
