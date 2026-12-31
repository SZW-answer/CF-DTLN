"""Relevance-propagation-aware neural network layers and causal normalization.

Implements:
  - Causal temporal normalization (`TimeNorm`) where step u only aggregates statistics
    over historical positions <= u, preventing temporal information leakage.
  - Relevance-propagating wrappers (`Linear`, `einsum`, `Add`, `Clone`, `LayerNorm`,
    `Softmax`, `Dropout`, `LeakyReLU`, `GELU`) supporting both AttnLRP (primary) and
    cross-layer Regression Relevance Propagation (RRP, initial-configuration compatibility).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

_RECORD_RELPROP = [False]


def set_relprop_recording(enabled: bool) -> None:
    """Toggle forward activation caching for layerwise relevance propagation.

    Keep disabled (`False`) during training and standard validation to minimize memory
    footprint; enable (`True`) only when running explicit layer-by-layer RRP.
    """
    _RECORD_RELPROP[0] = bool(enabled)


def safe_divide(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-9) -> torch.Tensor:
    """Numerically stable elementwise division preserving zero denominators."""
    den = b.clamp(min=eps) + b.clamp(max=-eps)
    den = den + den.eq(0).to(den.dtype) * eps
    return (a / den) * b.ne(0).to(b.dtype)


def _forward_hook(module, inputs, output):
    if not _RECORD_RELPROP[0]:
        module.X = None
        module.Y = None
        return
    if isinstance(inputs[0], (list, tuple)):
        cached = []
        for item in inputs[0]:
            x = item.detach()
            x.requires_grad_(True)
            cached.append(x)
        module.X = cached
    else:
        x = inputs[0].detach()
        x.requires_grad_(True)
        module.X = x
    module.Y = output


class RelProp(nn.Module):
    """Base mixin recording forward inputs/outputs when RRP recording is enabled."""

    def __init__(self):
        super().__init__()
        self.X = None
        self.Y = None
        self.register_forward_hook(_forward_hook)

    @staticmethod
    def gradprop(Z, X, S):
        return torch.autograd.grad(Z, X, S, retain_graph=True)

    def relprop(self, R):
        return R


class LeakyReLU(nn.LeakyReLU, RelProp):
    pass


class GELU(nn.GELU, RelProp):
    pass


class Softmax(nn.Softmax, RelProp):
    pass


class LayerNorm(nn.LayerNorm, RelProp):
    pass


class Dropout(nn.Dropout, RelProp):
    pass


class TimeNorm(RelProp):
    """Causal normalization of (B, V, K, F) along the temporal axis K.

    Statistics at step u depend strictly on positions 0..u (inclusive), preventing any
    future time step from influencing earlier normalized representations.

    Args:
        seq_len: Historical window length K.
        feature_dim: Per-step feature dimension F.
        kind: Either ``"layernorm"`` (zero-mean, unit-variance) or ``"rmsnorm"``.
        eps: Numerical stability constant.
    """

    def __init__(self, seq_len: int, feature_dim: int, kind: str = "layernorm", eps: float = 1e-5):
        super().__init__()
        if kind not in ("layernorm", "rmsnorm"):
            raise ValueError(f"Unsupported TimeNorm kind: {kind!r}")
        self.kind = kind
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(seq_len, feature_dim))
        self.bias = nn.Parameter(torch.zeros(seq_len, feature_dim)) if kind == "layernorm" else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cnt = torch.arange(1, x.shape[-2] + 1, device=x.device, dtype=x.dtype).view(-1, 1) * x.shape[-1]
        ms = (x * x).sum(-1, keepdim=True).cumsum(-2) / cnt
        if self.kind == "layernorm":
            mu = x.sum(-1, keepdim=True).cumsum(-2) / cnt
            y = (x - mu) / torch.sqrt((ms - mu * mu).clamp_min(0.0) + self.eps)
        else:
            y = x / torch.sqrt(ms + self.eps)
        y = y * self.weight
        return y + self.bias if self.bias is not None else y


class Add(RelProp):
    """Residual addition with proportional relevance redistribution."""

    def forward(self, inputs):
        return inputs[0] + inputs[1]

    def relprop(self, R):
        Z = self.forward(self.X)
        S = safe_divide(R, Z)
        C = self.gradprop(Z, self.X, S)
        return [self.X[0] * C[0], self.X[1] * C[1]]


class Clone(RelProp):
    """Fan-out tensor cloning that sums incoming relevance across branches."""

    def forward(self, x, num: int):
        self.num = num
        return [x for _ in range(num)]

    def relprop(self, R):
        Z = [self.X for _ in range(self.num)]
        S = [safe_divide(r, z) for r, z in zip(R, Z)]
        C = self.gradprop(Z, self.X, S)[0]
        return self.X * C


class einsum(RelProp):
    """Einstein summation with z-rule relevance propagation."""

    def __init__(self, equation: str):
        super().__init__()
        self.equation = equation

    def forward(self, *operands):
        return torch.einsum(self.equation, *operands)

    def relprop(self, R):
        Z = self.forward(self.X)
        S = safe_divide(R, Z)
        C = self.gradprop(Z, self.X, S)
        if not torch.is_tensor(self.X):
            return [self.X[0] * C[0], self.X[1] * C[1]]
        return self.X * C[0]


class RegRelProp(RelProp):
    """Linear layer z-rule relevance propagation."""

    def relprop(self, R):
        Z = F.linear(self.X, self.weight)
        S = safe_divide(R, Z)
        return self.X * torch.autograd.grad(Z, self.X, S)[0]


class Linear(nn.Linear, RegRelProp):
    pass

