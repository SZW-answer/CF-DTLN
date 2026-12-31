"""CF-DTLN architecture: Conditional Fusion Deep Temporal Lag Network.

Architecture overview:
  1. Conditioned Representation & Modulation Fusion:
       - Core series embedding with optional spatial positional encoding (GeoPE).
       - Dynamic condition temporal encoder with Conditional Attention (CAT).
       - Static attribute encoder + environmental/operating context fusion.
       - Conditional Modulation Module (CMM / FiLM) modulating both core embeddings
         and encoder outputs without appending context variables as candidate drivers.
  2. Condition-Gated Multivariate Causal Encoder:
       - Lag-Aware Convolution (LAC) with lower-triangular causal truncation and
         layer-specific shift masks (Layer 1: 'diag' blocks contemporaneous target
         self-reconstruction while allowing instantaneous cross-driver effects;
         Layers 2+: 'offdiag' prevents multi-layer target leakage).
       - Bounded, zero-initialized ConditionGate (CondGate) in (0, 2) conditioned on
         local dynamic conditions, within-window standardized anomalies, static attributes,
         and optional multiscale spatial Fourier features.
       - Multivariate Causal Attention (CA) with learnable pairwise mask, softmax
         temperature tau, causal TimeNorm, inter-layer residual Add skip connections,
         and positionwise feed-forward layers.
  3. Dual-Path Regression Decoder:
       - Linear decoder plus an optional explicit condition-modulated distributed-lag
         head (LagHead) parameterized with zero-anomaly anchoring and unconstrained polarity.
"""

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from .layers import (
    Add,
    Clone,
    Dropout,
    GELU,
    LayerNorm,
    LeakyReLU,
    Linear,
    Softmax,
    TimeNorm,
    einsum,
)

GEO_FOURIER_SCALES: Tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
N_GEO_FOURIER: int = 4 * len(GEO_FOURIER_SCALES)


def geo_fourier(
    lat: torch.Tensor,
    lon: torch.Tensor,
    scales: Tuple[float, ...] = GEO_FOURIER_SCALES,
) -> torch.Tensor:
    """Multiscale sinusoidal Fourier features of (lat, lon) in degrees: (B, 4 * len(scales))."""
    w = torch.tensor([2.0 * math.pi / s for s in scales], device=lat.device, dtype=lat.dtype)
    a = lat[:, None] * w
    b = lon[:, None] * w
    return torch.cat([torch.sin(a), torch.cos(a), torch.sin(b), torch.cos(b)], dim=-1)


class ConditionGate(nn.Module):
    """Time-varying condition gate g(u) in (0, 2) per head and (source, target) pair.

    Zero-initialized final layer ensures g = 1 at initialization so training begins from the
    unmodulated lag-aware convolution.
    """

    def __init__(self, in_dim: int, series_num: int, n_head: int, hidden: int = 64):
        super().__init__()
        self.V = series_num
        self.h = n_head
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_head * series_num * series_num),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.last: Optional[torch.Tensor] = None

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        """Map (B, K, in_dim) -> (B, h, source, target, K, 1)."""
        b, k, _ = c.shape
        g = 2.0 * torch.sigmoid(self.net(c)).view(b, k, self.h, self.V, self.V)
        self.last = g.detach()
        return g.permute(0, 2, 3, 4, 1).unsqueeze(-1)


class LagMixer(nn.Module):
    """Optional low-rank basis mixer for sample-varying lag-kernel deviations."""

    def __init__(self, in_dim: int, n_basis: int, series_num: int, n_head: int, hidden: int = 64):
        super().__init__()
        self.M = n_basis
        self.V = series_num
        self.h = n_head
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_basis * n_head * series_num * series_num),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.last: Optional[torch.Tensor] = None

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        a = self.net(z).view(z.shape[0], self.M, self.h, self.V, self.V)
        self.last = a.detach()
        return a


class LagHead(nn.Module):
    """Explicit condition-modulated distributed-lag head for the target channel.

    Computes:
        Delta_yhat_target = sum_{c=0}^{C-1} sum_{l=0}^{L-1} beta[c, l](z) * (x_c(t - l) - x_ref[c])

    Unconstrained polarity and magnitude allow driver effects to strengthen, vanish under
    environmental limitation, or reverse sign as conditions change. Zero-initialized output
    layer ensures zero contribution at initialization.
    """

    def __init__(
        self,
        in_dim: int,
        n_drivers: int,
        n_lags: int,
        hidden: int = 64,
        anchor: str = "zero",
    ):
        super().__init__()
        if anchor not in ("window", "zero"):
            raise ValueError(f"lag_head_anchor must be 'window' or 'zero', got {anchor!r}")
        self.C = n_drivers
        self.L = n_lags
        self.anchor = anchor
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_drivers * n_lags),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        if anchor == "zero":
            # Normalized value corresponding to zero physical anomaly for each candidate driver.
            self.register_buffer("x_ref", torch.zeros(n_drivers))
        self.last: Optional[torch.Tensor] = None

    def set_zero_reference(self, x_ref: torch.Tensor) -> None:
        """Set normalized zero-anomaly reference vector for ``anchor='zero'``."""
        if self.anchor != "zero":
            raise RuntimeError("set_zero_reference is only applicable when anchor='zero'.")
        self.x_ref.copy_(x_ref.to(self.x_ref.device, dtype=self.x_ref.dtype))

    def forward(self, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Compute explicit distributed-lag target contribution from context z and inputs x."""
        beta = self.net(z).view(z.shape[0], self.C, self.L)
        self.last = beta.detach()
        xd = x[:, :, : self.C, 0]                       # (B, K, C)
        lagged = xd.flip(1)[:, : self.L]                # (B, L, C), l=0 corresponds to newest step
        if self.anchor == "zero":
            anom = lagged - self.x_ref.to(lagged.dtype)
        else:
            anom = lagged - xd.mean(dim=1, keepdim=True).detach()
        return torch.einsum("bcl,blc->b", beta, anom)


class GeoPositionalEncoding(nn.Module):
    """Learnable coordinate embedding mapping normalized (lat/90, lon/180) to d_model."""

    def __init__(self, d_model: int):
        super().__init__()
        self.coord_encoder = nn.Sequential(
            nn.Linear(2, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, lat: torch.Tensor, lon: torch.Tensor) -> torch.Tensor:
        return self.coord_encoder(torch.stack([lat / 90.0, lon / 180.0], dim=-1))


class FiLM(nn.Module):
    """Feature-wise Linear Modulation (CMM): y = gamma(c) * x + beta(c)."""

    def __init__(self, cond_dim: int, feature_dim: int, hidden: int = 256):
        super().__init__()

        def _mlp():
            return nn.Sequential(
                Linear(cond_dim, hidden),
                GELU(),
                LayerNorm(hidden),
                Linear(hidden, hidden),
                GELU(),
                LayerNorm(hidden),
                Linear(hidden, feature_dim),
            )

        self.gamma_fc = _mlp()
        self.beta_fc = _mlp()
        nn.init.ones_(self.gamma_fc[-1].weight)
        nn.init.zeros_(self.gamma_fc[-1].bias)
        nn.init.zeros_(self.beta_fc[-1].weight)
        nn.init.zeros_(self.beta_fc[-1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma = self.gamma_fc(cond)
        beta = self.beta_fc(cond)
        while gamma.dim() < x.dim():
            gamma = gamma.unsqueeze(1)
            beta = beta.unsqueeze(1)
        return gamma * x + beta


class StaticEncoder(nn.Module):
    """Static unit/attribute encoder."""

    def __init__(self, static_dim: int, d_model: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(static_dim, max(1, d_model // 2)),
            nn.ReLU(),
            nn.Linear(max(1, d_model // 2), d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.encoder(s)


class AuxiliaryTemporalEncoder(nn.Module):
    """Dynamic condition encoder with Conditional Attention (CAT)."""

    def __init__(self, aux_num: int, seq_len: int, feature_dim: int, d_model: int, dropout: float):
        super().__init__()
        self.aux_num = aux_num
        self.temporal_encoder = nn.Sequential(
            nn.Linear(seq_len * feature_dim, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        attn_hidden = max(1, d_model // 4)
        self.attention_pool = nn.Sequential(
            nn.Linear(d_model, attn_hidden),
            nn.Tanh(),
            nn.Linear(attn_hidden, 1),
        )
        self.output_norm = nn.LayerNorm(d_model)
        self.last_weights: Optional[torch.Tensor] = None

    def forward(self, aux: torch.Tensor) -> torch.Tensor:
        """Encode dynamic conditions of shape (B, K, A, F) into (B, d_model)."""
        b = aux.shape[0]
        h = self.temporal_encoder(aux.permute(0, 2, 1, 3).reshape(b, self.aux_num, -1))
        w = torch.softmax(self.attention_pool(h), dim=1)
        self.last_weights = w.detach()[..., 0]          # (B, A)
        return self.output_norm((h * w).sum(dim=1))


class AuxiliaryFusionModule(nn.Module):
    """Conditional Modulation Fusion (CMF = CAT + StaticEncoder + CondFusion + CMM/FiLM)."""

    def __init__(
        self,
        d_model: int,
        aux_num: int,
        static_dim: int,
        seq_len: int,
        feature_dim: int,
        dropout: float,
    ):
        super().__init__()
        self.has_aux = aux_num > 0
        self.has_static = static_dim > 0
        if self.has_aux:
            self.aux_encoder = AuxiliaryTemporalEncoder(aux_num, seq_len, feature_dim, d_model, dropout)
        if self.has_static:
            self.static_encoder = StaticEncoder(static_dim, d_model)
        cond_dim = d_model * (int(self.has_aux) + int(self.has_static))
        self.cond_fusion = nn.Sequential(
            nn.Linear(cond_dim, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.film_embed = FiLM(d_model, d_model)
        self.film_encoder = FiLM(d_model, feature_dim)

    def encode_conditions(
        self,
        aux: Optional[torch.Tensor],
        static: Optional[torch.Tensor],
    ) -> torch.Tensor:
        parts = []
        if self.has_aux:
            if aux is None:
                raise ValueError("Model configured with aux_num > 0 requires dynamic conditions `aux`.")
            parts.append(self.aux_encoder(aux))
        if self.has_static:
            if static is None:
                raise ValueError("Model configured with static_dim > 0 requires static attributes `static`.")
            parts.append(self.static_encoder(static))
        return self.cond_fusion(torch.cat(parts, dim=-1))


class Embedding(nn.Module):
    """Q/K series embedding over steps 0..K-2 (excluding last step to prevent target leakage)."""

    def __init__(
        self,
        series_num: int,
        seq_len: int,
        feature_dim: int,
        d_model: int,
        dropout: float,
        use_geo: bool,
    ):
        super().__init__()
        self.series_num = series_num
        self.flat = (seq_len - 1) * feature_dim
        self.use_geo = use_geo
        self.feature_emb = Linear(self.flat, d_model, bias=True)
        self.feature_emb.weight.data.normal_(0.0, math.sqrt(2.0 / (self.flat + d_model)))
        self.norm = LayerNorm(d_model)
        self.drop_out = Dropout(dropout)
        if use_geo:
            self.geo_encoder = GeoPositionalEncoding(d_model)
            self.fusion_layer = Linear(d_model * 2, d_model, bias=True)
            self.fusion_norm = LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        lat: Optional[torch.Tensor] = None,
        lon: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        e = self.feature_emb(x[:, :, :-1].reshape(-1, self.series_num, self.flat))
        if self.use_geo:
            if lat is None or lon is None:
                raise ValueError("Model configured with use_geo=True requires `lat` and `lon`.")
            g = self.geo_encoder(lat, lon).unsqueeze(1).expand(-1, self.series_num, -1)
            e = self.fusion_norm(self.fusion_layer(torch.cat([e, g], dim=-1)))
        return self.drop_out(self.norm(e))


class CausalConv(nn.Module):
    """Lag-Aware Convolution (LAC) with causal lower-triangular truncation and pair shift."""

    def __init__(self, series_num: int, seq_len: int, n_head: int, shift: str, n_basis: int = 0):
        super().__init__()
        if shift not in ("diag", "offdiag"):
            raise ValueError(f"shift must be 'diag' or 'offdiag', got {shift!r}")
        self.series_num = series_num
        self.seq_len = seq_len
        self.n_head = n_head
        self.shift = shift
        self.per_sample = False
        self.n_basis = int(n_basis)

        self.K = nn.Parameter(torch.ones((n_head, series_num, series_num, seq_len)))
        if self.n_basis:
            self.D = nn.Parameter(0.1 * torch.randn((self.n_basis, n_head, series_num, series_num, seq_len)))
        self.mul = einsum("hxyji,bxif->bhxyjf")
        self.mul_b = einsum("bhxyji,bxif->bhxyjf")
        self.register_buffer("base", torch.arange(1, seq_len + 1, dtype=torch.float).reshape(1, 1, 1, 1, -1, 1))
        self.wgt = self.grad = self.rel = None

    def save_grad(self, g: torch.Tensor) -> None:
        self.grad = g

    def shift_mask(self, device: torch.device) -> torch.Tensor:
        """Boolean (V, V) mask selecting pairs shifted forward by one step."""
        eye = torch.eye(self.series_num, dtype=torch.bool, device=device)
        return eye if self.shift == "diag" else ~eye

    def kernel(self, K: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Construct lower-triangular causal convolution kernel."""
        K_raw = self.K if K is None else K
        k = torch.stack([torch.roll(K_raw, i + 1, dims=-1) for i in range(self.seq_len)], dim=-2)
        return torch.tril(k, diagonal=0)

    def forward(self, x: torch.Tensor, mix: Optional[torch.Tensor] = None) -> torch.Tensor:
        k = self.kernel()
        if self.n_basis:
            if mix is None:
                raise ValueError("lag_basis > 0 requires per-sample mixture weights `mix`.")
            d = self.kernel(self.D)
            if self.per_sample:
                k = (k.unsqueeze(0) + torch.einsum("brhxy,rhxyuv->bhxyuv", mix, d)).contiguous()
                out = self.mul_b([k, x])
            else:
                out = self.mul([k, x]) + torch.einsum(
                    "brhxy,brhxyjf->bhxyjf", mix, torch.einsum("rhxyji,bxif->brhxyjf", d, x)
                )
        elif self.per_sample:
            k = k.unsqueeze(0).expand(x.shape[0], *k.shape).contiguous()
            out = self.mul_b([k, x])
        else:
            out = self.mul([k, x])

        self.wgt = k
        if k.requires_grad:
            k.register_hook(self.save_grad)

        out = out / self.base
        m = self.shift_mask(x.device)
        sub = out[:, :, m].roll(1, dims=3)
        sub[:, :, :, 0] = 0.0
        out = out.clone()
        out[:, :, m] = sub
        return out

    def relprop(self, rel: torch.Tensor) -> torch.Tensor:
        if self.n_basis and not self.per_sample:
            raise ValueError("lag_basis > 0 requires model.set_per_sample(True) during RRP.")
        m = self.shift_mask(rel.device)
        rel = rel.clone()
        rel[:, :, m] = rel[:, :, m].roll(-1, dims=3)
        rel = rel * self.base
        rel_k, rel_x = (self.mul_b if self.per_sample else self.mul).relprop(rel)
        self.rel = rel_k
        return rel_x


class MultiVariateCausalAttention(nn.Module):
    """Multivariate Causal Attention (CA) with learnable pairwise mask."""

    def __init__(self, series_num: int, seq_len: int, d_model: int, n_head: int, tau: float):
        super().__init__()
        self.seq_len = seq_len
        self.d_tensor = d_model // n_head
        self.tau = tau
        self.qk_mul = einsum("bhid,bhdj->bhij")
        self.softmax = Softmax(dim=-1)
        self.mask = nn.Parameter(torch.ones((n_head, series_num, series_num)))
        self.hardmard_product = einsum("hij,bhij->bhij")
        self.mul = einsum("bhij,bhjitf->bhitf")
        self.wgt = self.grad = self.rel = None

    def save_grad(self, g: torch.Tensor) -> None:
        self.grad = g

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        score = self.qk_mul([q, k.transpose(2, 3)]) / math.sqrt(self.seq_len * self.d_tensor)
        A = self.softmax(self.hardmard_product([self.mask, score]) / self.tau)
        self.wgt = A
        if A.requires_grad:
            A.register_hook(self.save_grad)
        return self.mul([A, v])

    def relprop(self, rel: torch.Tensor):
        rel_A, rel_v = self.mul.relprop(rel)
        self.rel = rel_A
        rel_score = self.softmax.relprop(rel_A)
        _, rel_score = self.hardmard_product.relprop(rel_score)
        rel_score = rel_score * math.sqrt(self.seq_len * self.d_tensor)
        rel_q, rel_k = self.qk_mul.relprop(rel_score)
        return rel_q, rel_k.transpose(2, 3), rel_v


class MultiHeadAttention(nn.Module):
    """Multihead coupling of CA (query/key interaction) and condition-gated LAC (value path)."""

    def __init__(
        self,
        series_num: int,
        seq_len: int,
        feature_dim: int,
        d_model: int,
        n_head: int,
        tau: float,
        shift: str,
        n_basis: int = 0,
    ):
        super().__init__()
        self.n_head = n_head
        self.series_num = series_num
        self.seq_len = seq_len
        self.feature_dim = feature_dim
        self.attention = MultiVariateCausalAttention(series_num, seq_len, d_model, n_head, tau)
        self.Wq = Linear(d_model, d_model, bias=True)
        self.Wk = Linear(d_model, d_model, bias=True)
        self.Wv = CausalConv(series_num, seq_len, n_head, shift, n_basis)
        self.w_concat = Linear(n_head * feature_dim, feature_dim, bias=False)

    def split(self, t: torch.Tensor) -> torch.Tensor:
        b, l, d = t.size()
        return t.view(b, l, self.n_head, d // self.n_head).transpose(1, 2)

    def concat(self, t: torch.Tensor) -> torch.Tensor:
        b, h, l, d = t.size()
        return t.permute(0, 2, 1, 3).contiguous().view(b, l, h * d)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        gate: Optional[torch.Tensor] = None,
        mix: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q = self.split(self.Wq(q))
        k = self.split(self.Wk(k))
        v = self.Wv(v, mix)
        if gate is not None:
            v = v * gate
        out = self.attention(q, k, v)
        out = self.concat(out.reshape(-1, self.n_head, self.series_num * self.seq_len, self.feature_dim))
        return self.w_concat(out.reshape(-1, self.series_num, self.seq_len, self.n_head * self.feature_dim))

    def relprop(self, rel: torch.Tensor):
        rel = self.w_concat.relprop(rel)
        rel = self.split(rel.reshape(-1, self.series_num * self.seq_len, self.n_head * self.feature_dim))
        rel = rel.reshape(-1, self.n_head, self.series_num, self.seq_len, self.feature_dim)
        rel_q, rel_k, rel_v = self.attention.relprop(rel)
        return (
            self.Wq.relprop(self.concat(rel_q)),
            self.Wk.relprop(self.concat(rel_k)),
            self.Wv.relprop(rel_v),
        )


class PositionwiseFeedForward(nn.Module):
    """Positionwise feed-forward block with LeakyReLU."""

    def __init__(self, dim: int, hidden: int, dropout: float):
        super().__init__()
        self.linear1 = Linear(dim, hidden, bias=True)
        self.linear2 = Linear(hidden, dim, bias=True)
        self.activation = LeakyReLU()
        self.dropout = Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.dropout(self.activation(self.linear1(x))))

    def relprop(self, rel: torch.Tensor) -> torch.Tensor:
        return self.linear1.relprop(self.activation.relprop(self.dropout.relprop(self.linear2.relprop(rel))))


class EncoderLayer(nn.Module):
    """Single CF-DTLN encoder layer: CondGate + LAC + CA + causal TimeNorm + FFN."""

    def __init__(
        self,
        series_num: int,
        seq_len: int,
        feature_dim: int,
        d_model: int,
        n_head: int,
        ffn_hidden: int,
        dropout: float,
        tau: float,
        shift: str,
        norm: str = "layernorm",
        gate_dim: int = 0,
        gate_hidden: int = 64,
        n_basis: int = 0,
        mix_dim: int = 0,
    ):
        super().__init__()
        self.gate = ConditionGate(gate_dim, series_num, n_head, gate_hidden) if gate_dim else None
        self.mixer = LagMixer(mix_dim, n_basis, series_num, n_head, gate_hidden) if n_basis else None
        self.qk = Clone()
        self.attention = MultiHeadAttention(series_num, seq_len, feature_dim, d_model, n_head, tau, shift, n_basis)
        self.norm1 = TimeNorm(seq_len, feature_dim, kind=norm)
        self.dropout1 = Dropout(dropout)
        self.ffn = PositionwiseFeedForward(feature_dim, ffn_hidden, dropout)
        self.norm2 = TimeNorm(seq_len, feature_dim, kind=norm)
        self.dropout2 = Dropout(dropout)

    def forward(
        self,
        x_embedding: torch.Tensor,
        x: torch.Tensor,
        gate_in: Optional[torch.Tensor] = None,
        mix_in: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q, k = self.qk(x_embedding, 2)
        g = self.gate(gate_in) if self.gate is not None else None
        w = self.mixer(mix_in) if self.mixer is not None else None
        x = self.dropout1(self.norm1(self.attention(q=q, k=k, v=x, gate=g, mix=w)))
        return self.dropout2(self.norm2(self.ffn(x)))

    def relprop(self, rel: torch.Tensor):
        rel = self.ffn.relprop(self.norm2.relprop(self.dropout2.relprop(rel)))
        rel_q, rel_k, rel_v = self.attention.relprop(self.norm1.relprop(self.dropout1.relprop(rel)))
        return self.qk.relprop((rel_q, rel_k)), rel_v


class Encoder(nn.Module):
    """L-layer condition-modulated multivariate causal encoder."""

    def __init__(
        self,
        series_num: int,
        seq_len: int,
        feature_dim: int,
        d_model: int,
        n_head: int,
        n_layers: int,
        ffn_hidden: int,
        dropout: float,
        tau: float,
        use_geo: bool,
        aux_num: int,
        static_dim: int,
        norm: str = "layernorm",
        cond_gate: bool = False,
        gate_hidden: int = 64,
        gate_anom: bool = False,
        lag_basis: int = 0,
    ):
        super().__init__()
        self.use_geo = use_geo
        self.gate_anom = gate_anom
        n_aux = aux_num * (2 if gate_anom else 1)
        gate_dim = (n_aux + static_dim + (N_GEO_FOURIER if use_geo else 0)) if cond_gate else 0
        if cond_gate and gate_dim == 0:
            raise ValueError("cond_gate=True requires aux_num > 0, static_dim > 0, or use_geo=True.")
        self.cond_gate = bool(gate_dim)

        mix_dim = (aux_num + static_dim + (N_GEO_FOURIER if use_geo else 0)) if lag_basis else 0
        if lag_basis and mix_dim == 0:
            raise ValueError("lag_basis > 0 requires aux_num > 0, static_dim > 0, or use_geo=True.")
        self.lag_basis = int(lag_basis)

        self.emb = Embedding(series_num, seq_len, feature_dim, d_model, dropout, use_geo)
        self.layers = nn.ModuleList(
            [
                EncoderLayer(
                    series_num=series_num,
                    seq_len=seq_len,
                    feature_dim=feature_dim,
                    d_model=d_model,
                    n_head=n_head,
                    ffn_hidden=ffn_hidden,
                    dropout=dropout,
                    tau=tau,
                    shift="diag" if i == 0 else "offdiag",
                    norm=norm,
                    gate_dim=gate_dim,
                    gate_hidden=gate_hidden,
                    n_basis=lag_basis,
                    mix_dim=mix_dim,
                )
                for i in range(n_layers)
            ]
        )
        # Residual skip connections between encoder layers (never from raw input).
        self.adds = nn.ModuleList([Add() for _ in range(max(0, n_layers - 1))])
        self.has_cond = aux_num > 0 or static_dim > 0
        if self.has_cond:
            self.aux_fusion = AuxiliaryFusionModule(d_model, aux_num, static_dim, seq_len, feature_dim, dropout)

    def gate_inputs(
        self,
        x: torch.Tensor,
        lat: Optional[torch.Tensor],
        lon: Optional[torch.Tensor],
        aux: Optional[torch.Tensor],
        static: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Assemble (B, K, gate_dim) context tensor for CondGate."""
        b, _, k, _ = x.shape
        parts = []
        if aux is not None:
            a = aux[..., 0]
            parts.append(a)
            if self.gate_anom:
                parts.append((a - a.mean(dim=1, keepdim=True)) / (a.std(dim=1, keepdim=True) + 1e-3))
        if static is not None:
            parts.append(static[:, None, :].expand(b, k, -1))
        if self.use_geo:
            if lat is None or lon is None:
                raise ValueError("use_geo=True requires `lat` and `lon`.")
            parts.append(geo_fourier(lat, lon)[:, None, :].expand(b, k, -1))
        return torch.cat(parts, dim=-1).to(x.dtype)

    def mix_inputs(
        self,
        x: torch.Tensor,
        lat: Optional[torch.Tensor],
        lon: Optional[torch.Tensor],
        aux: Optional[torch.Tensor],
        static: Optional[torch.Tensor],
    ) -> torch.Tensor:
        parts = []
        if aux is not None:
            parts.append(aux[..., 0].mean(dim=1))
        if static is not None:
            parts.append(static)
        if self.use_geo:
            if lat is None or lon is None:
                raise ValueError("use_geo=True requires `lat` and `lon`.")
            parts.append(geo_fourier(lat, lon))
        return torch.cat(parts, dim=-1).to(x.dtype)

    def forward(
        self,
        x: torch.Tensor,
        lat: Optional[torch.Tensor] = None,
        lon: Optional[torch.Tensor] = None,
        aux: Optional[torch.Tensor] = None,
        static: Optional[torch.Tensor] = None,
        x_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass through embedding, CMF, and L condition-gated causal encoder layers.

        Passing a separate detached copy via ``x_emb`` allows a single backward pass to
        decompose the input gradient cleanly into the lag-kernel value path (``x.grad``)
        and the Q/K attention re-weighting path (``x_emb.grad``).
        """
        embedding = self.emb(x if x_emb is None else x_emb, lat, lon)
        cond = None
        if self.has_cond:
            cond = self.aux_fusion.encode_conditions(aux, static)
            embedding = self.aux_fusion.film_embed(embedding, cond.unsqueeze(1))
        gate_in = self.gate_inputs(x, lat, lon, aux, static) if self.cond_gate else None
        mix_in = self.mix_inputs(x, lat, lon, aux, static) if self.lag_basis else None

        for i, layer in enumerate(self.layers):
            if i > 0:
                x = self.adds[i - 1]([x, layer(embedding, x, gate_in, mix_in)])
            else:
                x = layer(embedding, x, gate_in, mix_in)

        if self.has_cond:
            x = self.aux_fusion.film_encoder(x, cond.unsqueeze(1).unsqueeze(2))
        return x

    def relprop(self, rel: torch.Tensor) -> torch.Tensor:
        for i in reversed(range(len(self.layers))):
            if i > 0:
                r_skip, r_branch = self.adds[i - 1].relprop(rel)
                _, r_in = self.layers[i].relprop(r_branch)
                rel = r_skip + r_in
            else:
                _, rel = self.layers[i].relprop(rel)
        return rel


class PredictModel(nn.Module):
    """Full CF-DTLN predictive causal and distributed-lag network.

    Expected tensor shapes:
      - ``x``: ``(B, K, V, F)`` core series with candidate drivers at ``0..V-2`` and target at ``V-1``.
      - ``lat``, ``lon``: ``(B,)`` spatial coordinates in degrees (required if ``use_geo=True``).
      - ``aux``: ``(B, K, A, F)`` dynamic environmental condition series (if ``aux_num > 0``).
      - ``static``: ``(B, S)`` static geographic / physical attributes (if ``static_dim > 0``).

    Output shape:
      - ``(B, 1, V, 1)`` predicted values at the final step of the window.
    """

    def __init__(
        self,
        series_num: int,
        seq_len: int,
        d_model: int = 512,
        n_head: int = 4,
        n_layers: int = 4,
        ffn_hidden: int = 1024,
        dropout: float = 0.0,
        tau: float = 1.0,
        use_geo: bool = False,
        aux_num: int = 0,
        static_dim: int = 0,
        feature_dim: int = 1,
        norm: str = "layernorm",
        cond_gate: bool = True,
        gate_hidden: int = 64,
        gate_anom: bool = True,
        out_init: str = "centered",
        lag_basis: int = 0,
        lag_head: int = 0,
        lag_head_anchor: str = "zero",
    ):
        super().__init__()
        self.seq_len = seq_len
        self.series_num = series_num
        self.use_geo = use_geo
        self.aux_num = aux_num
        self.static_dim = static_dim

        self.encoder = Encoder(
            series_num=series_num,
            seq_len=seq_len,
            feature_dim=feature_dim,
            d_model=d_model,
            n_head=n_head,
            n_layers=n_layers,
            ffn_hidden=ffn_hidden,
            dropout=dropout,
            tau=tau,
            use_geo=use_geo,
            aux_num=aux_num,
            static_dim=static_dim,
            norm=norm,
            cond_gate=cond_gate,
            gate_hidden=gate_hidden,
            gate_anom=gate_anom,
            lag_basis=lag_basis,
        )

        self.lag_head: Optional[LagHead] = None
        if lag_head:
            if not 0 < lag_head <= seq_len:
                raise ValueError(f"lag_head must be in 1..{seq_len}, got {lag_head}")
            head_dim = static_dim + 2 * aux_num + (N_GEO_FOURIER if use_geo else 0)
            if head_dim == 0:
                raise ValueError("lag_head > 0 requires aux_num > 0, static_dim > 0, or use_geo=True.")
            self.lag_head = LagHead(head_dim, series_num - 1, int(lag_head), gate_hidden, lag_head_anchor)

        self.fc = Linear(feature_dim, 1, bias=True)
        if out_init == "centered":
            nn.init.constant_(self.fc.weight, 0.1)
            nn.init.constant_(self.fc.bias, 0.55)
        elif out_init == "zero_centered":
            nn.init.constant_(self.fc.weight, 0.1)
            nn.init.constant_(self.fc.bias, 0.0)
        elif out_init != "uniform":
            raise ValueError(f"Unsupported out_init: {out_init!r}")

    @classmethod
    def from_config(cls, cfg: Dict, n_core: int, n_aux: int = 0, n_static: int = 0) -> "PredictModel":
        m = cfg["model"]
        seq_len = int(cfg["window"]["seq_len"])
        return cls(
            series_num=n_core,
            seq_len=seq_len,
            d_model=int(m.get("d_model", 512)),
            n_head=int(m.get("n_head", 4)),
            n_layers=int(m.get("n_layers", 4)),
            ffn_hidden=int(m.get("ffn_hidden", 1024)),
            dropout=float(m.get("dropout", 0.0)),
            tau=float(m.get("tau", 1.0)),
            use_geo=bool(m.get("use_geo", False)),
            aux_num=n_aux,
            static_dim=n_static,
            norm=str(m.get("norm", "layernorm")),
            cond_gate=bool(m.get("cond_gate", False)),
            gate_hidden=int(m.get("gate_hidden", 64)),
            gate_anom=bool(m.get("gate_anom", False)),
            out_init=str(m.get("out_init", "centered")),
            lag_basis=int(m.get("lag_basis", 0)),
            lag_head=int(m.get("lag_head", 0)),
            lag_head_anchor=str(m.get("lag_head_anchor", "zero")),
        )

    def head_inputs(
        self,
        lat: Optional[torch.Tensor],
        lon: Optional[torch.Tensor],
        aux: Optional[torch.Tensor],
        static: Optional[torch.Tensor],
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Assemble (B, head_dim) context vector z for LagHead."""
        parts = []
        if static is not None:
            parts.append(static)
        if aux is not None:
            parts.extend([aux[..., 0].mean(dim=1), aux[:, -1, :, 0]])
        if self.use_geo:
            if lat is None or lon is None:
                raise ValueError("use_geo=True requires `lat` and `lon`.")
            parts.append(geo_fourier(lat, lon))
        return torch.cat(parts, dim=-1).to(dtype)

    def forward(
        self,
        x: torch.Tensor,
        lat: Optional[torch.Tensor] = None,
        lon: Optional[torch.Tensor] = None,
        aux: Optional[torch.Tensor] = None,
        static: Optional[torch.Tensor] = None,
        x_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        xe = None if x_emb is None else x_emb.permute(0, 2, 1, 3)
        enc = self.encoder(x.permute(0, 2, 1, 3), lat, lon, aux, static, xe)
        out = self.fc(enc).permute(0, 2, 1, 3)[:, -1:, ...]
        if self.lag_head is not None:
            h = self.lag_head(self.head_inputs(lat, lon, aux, static, x.dtype), x)
            out = torch.cat([out[:, :, :-1], out[:, :, -1:] + h.view(-1, 1, 1, 1)], dim=2)
        return out

    def set_per_sample(self, flag: bool) -> None:
        """Enable or disable per-sample lag-kernel expansion for batched RRP attribution."""
        for layer in self.encoder.layers:
            layer.attention.Wv.per_sample = bool(flag)

    def regularization(self) -> torch.Tensor:
        """Optional L1 sparsity penalty on lag kernels and causal pair masks."""
        reg = 0.0
        for layer in self.encoder.layers:
            att = layer.attention
            reg = reg + att.Wv.K.abs().sum(dim=-1).mean() + att.attention.mask.abs().sum(dim=-1).mean()
        return reg / len(self.encoder.layers)

    def relprop(self, rel: torch.Tensor) -> torch.Tensor:
        """Propagate target relevance backwards through the encoder layers."""
        pad = torch.zeros(
            (rel.shape[0], self.seq_len - 1, rel.shape[2], rel.shape[3]),
            device=rel.device,
            dtype=rel.dtype,
        )
        r = torch.cat((pad, rel), dim=1).permute(0, 2, 1, 3)
        r = self.encoder.relprop(self.fc.relprop(r))
        return r.permute(0, 2, 1, 3)


# Friendly public alias
CFDTLN = PredictModel

