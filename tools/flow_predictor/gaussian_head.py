"""Gaussian baseline over the prediction horizon: frozen MSE mean + learned low-rank covariance.

The residual trajectory (F, d_r) is flattened step-major to D = F * d_r values (index j * d_r + c,
step j = 0 .. F-1, axis c). In the normalized residual units of the mean network (res_mean, res_std of
regression.py / flow_matching.py) the prediction is

    R ~ N(mu, Sigma),   mu = Regression._predict(C)  (frozen),   Sigma = L L^T + diag(exp(s) + DIAG_FLOOR)

with L (D, r) and s (D,) from a small MLP on features of the context: the frozen backbone's context
encoding (`net.encode_context(norm_ctx(C))`, features='backbone') or the normalized context itself
(features='context', the head is then its own small context encoder). The physical rollout is
deterministic, so the covariance of the predicted angular velocity is that of the residual, scaled per
axis by res_std.

`condition_gaussian` is the Gaussian counterpart of the eq. 8 weighting: a Kalman / Gaussian-process
update of the whole horizon on the gyro samples measured since t_k.
"""
import numpy as np
import torch
from torch import nn
from torch.distributions import LowRankMultivariateNormal

DIAG_FLOOR = 1e-4            # normalized units^2, keeps Sigma positive definite


class CovarianceHead(nn.Module):
    """Features (B, in_dim) -> L (B, D, r), diagonal (B, D) of a normalized covariance.

    Trained on precomputed features and residuals around the frozen mean (`loss`), so train.fit can be
    reused: forward(delta, x) is the loss, delta = normalized target - normalized mean, (B, D).
    """

    def __init__(self, in_dim: int, size: int, rank: int, hidden: int = 256, layers: int = 2):
        super().__init__()
        self.in_dim, self.size, self.rank, self.hidden, self.layers = in_dim, size, rank, hidden, layers
        mods, d = [], in_dim
        for _ in range(layers):
            mods += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        out = nn.Linear(d, size * rank + size)
        with torch.no_grad():           # start near Sigma = I; L small but not 0 (L = 0 is a saddle of the NLL)
            out.weight.mul_(0.01)
            out.bias.zero_()
        mods.append(out)
        self.mlp = nn.Sequential(*mods)
        self.register_buffer('x_mean', torch.zeros(in_dim))
        self.register_buffer('x_std', torch.ones(in_dim))

    def args(self):
        return {'in_dim': self.in_dim, 'size': self.size, 'rank': self.rank, 'hidden': self.hidden,
                'layers': self.layers}

    @torch.no_grad()
    def set_normalization(self, x, eps=1e-6):
        self.x_mean.copy_(x.mean(0))
        self.x_std.copy_(x.std(0).clamp_min(eps))

    def factors(self, x):
        h = self.mlp((x - self.x_mean) / self.x_std)
        b = x.shape[0]
        L = h[:, :self.size * self.rank].reshape(b, self.size, self.rank)
        diag = torch.exp(h[:, self.size * self.rank:]) + DIAG_FLOOR
        return L, diag

    def distribution(self, x):
        L, diag = self.factors(x)
        return LowRankMultivariateNormal(torch.zeros_like(diag), L, diag)

    def loss(self, delta, x, tau=None, noise=None, reduction='mean'):
        """Gaussian NLL per dimension of delta (B, D). tau and noise are accepted and ignored (train.fit)."""
        per_sample = -self.distribution(x).log_prob(delta) / self.size
        if reduction == 'none':
            return per_sample
        if reduction == 'mean':
            return per_sample.mean()
        raise ValueError(f'unknown reduction {reduction!r}')

    def forward(self, delta, x):
        return self.loss(delta, x)


def model_from_checkpoint(ck):
    """Network of a train.py checkpoint dict (as evaluate.load_checkpoint, without reading a file)."""
    from dataset import WindowConfig
    from train import build_model
    cfg = WindowConfig(**ck['window'])
    model = build_model(ck['model'], cfg.horizon, cfg.context_dim, ck['net_args'], ck.get('objective', 'flow'))
    model.load_state_dict(ck['state_dict'])
    return model.eval(), cfg


class GaussianPredictor(nn.Module):
    """Frozen Regression mean + CovarianceHead."""

    def __init__(self, mean_model, head, features='backbone'):
        super().__init__()
        if features not in ('backbone', 'context'):
            raise ValueError(f'unknown features {features!r}')
        self.mean_model, self.head, self.features = mean_model, head, features
        for p in self.mean_model.parameters():
            p.requires_grad_(False)

    @property
    def horizon(self):
        return self.mean_model.horizon

    @property
    def dim(self):
        return self.mean_model.dim

    @torch.no_grad()
    def mean_and_features(self, context):
        """Normalized mean (B, D) and head input (B, in_dim) of physical-unit contexts (B, d_c)."""
        mm = self.mean_model
        ctx = mm._norm_ctx(context)
        cond = mm.net.encode_context(ctx)
        z = torch.zeros(context.shape[0], mm.horizon, mm.dim, dtype=context.dtype)
        tau = torch.zeros(context.shape[0], dtype=context.dtype)
        mean = mm.net(z, tau, cond).reshape(context.shape[0], -1)       # = Regression._predict
        return mean, (cond if self.features == 'backbone' else ctx)

    def scale(self):
        """Per flattened dimension: res_std (D,) and res_mean (D,), step-major."""
        mm = self.mean_model
        return mm.res_std.repeat(mm.horizon), mm.res_mean.repeat(mm.horizon)

    @torch.no_grad()
    def predict(self, context):
        """Residual mean (B, F, d_r) and covariance (B, D, D) in physical units."""
        mean, x = self.mean_and_features(context)
        L, diag = self.head.factors(x)
        std, off = self.scale()
        cov = L @ L.transpose(1, 2) + torch.diag_embed(diag)
        cov = cov * std[:, None] * std[None, :]
        return (mean * std + off).reshape(-1, self.horizon, self.dim), cov

    def save(self, path, mean_checkpoint, **extra):
        torch.save({'kind': 'gaussian', 'features': self.features, 'head_args': self.head.args(),
                    'head_state': {k: v.cpu() for k, v in self.head.state_dict().items()},
                    'mean_checkpoint': mean_checkpoint, **extra}, path)

    @classmethod
    def load(cls, path, device='cpu'):
        ck = torch.load(path, map_location='cpu', weights_only=True)
        if ck.get('kind') != 'gaussian':
            raise SystemExit(f'{path} is not a train_gaussian.py checkpoint')
        mean_model, cfg = model_from_checkpoint(ck['mean_checkpoint'])
        head = CovarianceHead(**ck['head_args'])
        head.load_state_dict(ck['head_state'])
        model = cls(mean_model, head, ck['features']).to(device).eval()
        return model, cfg, ck


def condition_gaussian(mu, cov, y, r_diag, query):
    """Condition N(mu, cov) on noisy observations of its first n_o dimensions.

    mu (B, D), cov (B, D, D); y (B, n_o) observations of dims 0 .. n_o-1 (the gyro at steps 1..n, step-major);
    r_diag (n_o,) or (B, n_o) measurement noise variances; query: indices of the dims to return.

        mu_f|y = mu_f + S_fo (S_oo + R)^-1 (y - mu_o),   S_f|y = S_ff - S_fo (S_oo + R)^-1 S_of

    Returns mean (B, q) and covariance (B, q, q), as torch tensors of the dtype of mu. With n_o = 0 the
    prior marginal of the query dims. Cholesky solve, batched over B.
    """
    mu, cov, y = (torch.as_tensor(v) for v in (mu, cov, y))
    query = torch.as_tensor(query, dtype=torch.long)
    cov_ff = cov[:, query][:, :, query]
    n_o = y.shape[-1]
    if n_o == 0:
        return mu[:, query], cov_ff
    r = torch.as_tensor(r_diag, dtype=mu.dtype).expand(mu.shape[0], n_o)
    chol = torch.linalg.cholesky(cov[:, :n_o, :n_o] + torch.diag_embed(r))
    rhs = torch.cat([(y - mu[:, :n_o])[..., None], cov[:, :n_o, query]], dim=-1)
    sol = torch.cholesky_solve(rhs, chol)
    s_fo = cov[:, query, :n_o]
    mean = mu[:, query] + (s_fo @ sol[..., :1])[..., 0]
    return mean, cov_ff - s_fo @ sol[..., 1:]


def gyro_noise_diag(n, sigma_gyr2, p0, p1):
    """Eq. 8 noise model for the gyro at steps 1..n, flattened step-major: (3n,) of sigma_gyr2 + p0 + j p1."""
    j = np.repeat(np.arange(1, n + 1), len(sigma_gyr2))
    return np.tile(np.asarray(sigma_gyr2, dtype=float), n) + p0 + j * p1

