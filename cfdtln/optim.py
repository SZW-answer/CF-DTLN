"""Hybrid Muon + AdamW optimization for CF-DTLN.

Muon applies Newton-Schulz orthogonalized momentum updates to 2-D matrix weights, while
AdamW updates all parameters with dedicated parameter groups for structural lag kernels,
causal pair masks, condition gates, and the explicit distributed-lag head (without weight
decay on lag kernels or lag weights to avoid biasing learned lag shapes).
"""

import math
from typing import List, Optional

import torch
from torch import optim


def _zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Approximate the matrix sign / orthogonal polar factor via 5 Newton-Schulz iterations."""
    a, b, c = (3.4445, -4.7750, 2.0315)
    # Use bfloat16 on CUDA when supported; fall back smoothly to float32 on CPU.
    compute_dtype = torch.bfloat16 if (G.is_cuda and torch.cuda.is_bf16_supported()) else torch.float32
    X = G.to(compute_dtype)
    X = X / (X.norm() + eps)
    transposed = G.size(0) > G.size(1)
    if transposed:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * (A @ A)) @ X
    if transposed:
        X = X.T
    return X


class Muon(optim.Optimizer):
    """Momentum Orthogonalized by Newton-Schulz (2-D parameters only)."""

    def __init__(self, params, lr: float = 0.02, momentum: float = 0.95, nesterov: bool = True, ns_steps: int = 5):
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None or p.grad.ndim != 2:
                    continue
                g = p.grad
                buf = self.state[p].setdefault("momentum_buffer", torch.zeros_like(g))
                buf.mul_(group["momentum"]).add_(g)
                g_eff = g.add(buf, alpha=group["momentum"]) if group["nesterov"] else buf
                upd = _zeropower_via_newtonschulz5(g_eff, steps=group["ns_steps"])
                scale = group["lr"] * 0.2 * math.sqrt(max(g.size(0), g.size(1)))
                p.add_(upd.to(p.dtype), alpha=-scale)
        return loss


def structural_params(model: torch.nn.Module) -> List[torch.nn.Parameter]:
    """Lag-aware convolution kernels (Wv.K, Wv.D) and causal attention pair masks."""
    return [
        p for n, p in model.named_parameters()
        if n.endswith("Wv.K") or n.endswith("Wv.D") or n.endswith("attention.attention.mask")
    ]


def gate_params(model: torch.nn.Module) -> List[torch.nn.Parameter]:
    """Condition-dependent gate networks (CondGate)."""
    return [p for n, p in model.named_parameters() if ".gate.net." in n]


def mixer_params(model: torch.nn.Module) -> List[torch.nn.Parameter]:
    """Optional per-sample lag-kernel deviation mixer parameters (LagMixer)."""
    return [p for n, p in model.named_parameters() if ".mixer.net." in n]


def head_params(model: torch.nn.Module) -> List[torch.nn.Parameter]:
    """Explicit condition-modulated distributed-lag head parameters (LagHead)."""
    return [p for n, p in model.named_parameters() if n.startswith("lag_head.")]


def build_optimizers(
    model: torch.nn.Module,
    lr: float = 3e-4,
    kernel_lr: Optional[float] = 1e-2,
    gate_lr: Optional[float] = 3e-3,
    weight_decay: float = 0.05,
    use_muon: bool = True,
) -> List[optim.Optimizer]:
    """Construct the hybrid Muon + AdamW optimizer pair used across CF-DTLN experiments.

    Parameter groups in AdamW:
      - ``kernel_lr`` (wd=0.0): lag-aware convolution kernels and causal pair masks.
      - ``gate_lr`` (wd=0.01 for CondGate; wd=0.0 for LagHead/LagMixer): modulation modules.
      - ``lr`` (wd=``weight_decay``): remaining backbone and fusion parameters.
    """
    params = list(model.parameters())
    special = [
        (structural_params(model), kernel_lr, 0.0),
        (gate_params(model), gate_lr, 0.01),
        (mixer_params(model), gate_lr, 0.0),
        (head_params(model), gate_lr, 0.0),
    ]
    taken = set()
    groups = []
    for ps, glr, wd in special:
        if glr is None:
            continue
        ids = {id(p) for p in ps} - taken
        taken |= ids
        matched = [p for p in params if id(p) in ids]
        if matched:
            groups.append({"params": matched, "lr": glr, "weight_decay": wd})

    base_params = [p for p in params if id(p) not in taken]
    groups.insert(0, {"params": base_params, "lr": lr, "weight_decay": weight_decay})

    adamw = optim.AdamW([g for g in groups if g["params"]], lr=lr)
    if use_muon:
        return [Muon(model.parameters(), lr=lr), adamw]
    return [adamw]

