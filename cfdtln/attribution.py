"""Target-oriented distributed-lag causal attribution and modulation analysis.

Implements unified single-pass distributed-lag attribution across both full (with LagHead)
and base (without LagHead) configurations, with zero fusion hyperparameters and exact
conservation laws:

  1. Single Reference-Calibrated AttnLRP Backward Pass:
       Freeze trained parameters theta*. For each unit p and valid window b = (p, t),
       isolate target channel q to obtain scalar psi_b^(q) and run one reference-calibrated
       AttnLRP backward pass (uniform 50/50 split on attention products QK^T and AV,
       identity std rule on LayerNorm/TimeNorm; automatically covering both the causal
       encoder and LagHead when active).

  2. Input-Side Reference-Calibrated AttnLRP:
       Computes lag-resolved signed relevance, window-total relevance, per-unit RMS
       strength, lag spectrum, normalized driver share, and unit lag profile, indexed
       consistently by backward lag tau = 0..K-1 (tau = 0 is the terminal window step
       K-1; tau = K-1 is the earliest step 0). Polarity and dynamic condition modulation
       are extracted directly from the same backward pass.

  3. Same-Pass Structural Interaction & Lag-Kernel Persistence:
       From the same backward pass at each encoder layer l = 1..L, records positive
       gradient-modulated relevances on attention A_b^(l) and shift-aligned causal lag
       kernels kappa_tilde^(l). Averages over valid windows and heads within each unit p,
       aggregates across layers via log-domain geometric mean, and extracts pair
       persistence and terminal-row lag spectra. When LagHead is active, the same pass
       also records its kernel relevance and combines parallel encoder and LagHead
       structural profiles using parameter-free path-energy weights derived from
       std(Yhat^enc) vs std(Yhat^lh) (degenerating cleanly to encoder-only A and
       kappa_tilde when LagHead is absent).

  4. Parameter-Free Geometric Fusion & Optimal Lag Extraction:
       Fuses input-side and structural-side evidence via parameter-free geometric (AND)
       gating to yield unified driver shares, physical causal strengths, normalized lag
       distributions, and absolute distributed-lag response curves, strictly conserving
       both total external strength and lag-sum energy. Optimal response lags are then
       extracted directly from the fused distributed-lag curves.

  5. Optional Secondary Cross-Check — Integrated Gradients (IG; Sundararajan et al., 2017):
       Provided separately via `compute_ig_crosscheck(...)` strictly as an optional
       consistency check; single-pass AttnLRP distributed-lag attribution above is the
       primary attribution method.
"""

import math
from contextlib import contextmanager
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from . import layers as L
from .layers import set_relprop_recording


def _half(t: torch.Tensor) -> torch.Tensor:
    """Identity in forward pass; halves gradient in backward pass (AttnLRP uniform rule)."""
    return 0.5 * t + 0.5 * t.detach()


@contextmanager
def attnlrp_rules(capture_structural: bool = False):
    """Context manager enabling AttnLRP propagation rules (Achtibat et al., 2024).

    Forward predictions are numerically unchanged while the backward pass executes:
      - Uniform rule (50/50 split) on multiplicative attention interactions QK^T and AV.
      - Identity rule (detached denominator std) on LayerNorm and causal TimeNorm.
      - Exact LRP-0 propagation through Linear, CausalConv (LAC), CondGate, FiLM,
        LagHead, and LeakyReLU layers.

    When ``capture_structural=True``, the same forward pass also exposes per-sample
    attention tensors ``A_b^(l)`` and shift-aligned causal lag kernels ``kappa_tilde_b^(l)``
    so input-side and structural-side attributions are obtained in ONE backward pass
    without mutating frozen model parameter gradients.
    """
    from .model import CausalConv, MultiVariateCausalAttention

    att_orig = MultiVariateCausalAttention.forward
    conv_orig = CausalConv.forward
    ln_orig = L.LayerNorm.forward
    tn_orig = L.TimeNorm.forward

    def _att_lrp(self, q, k, v):
        score = self.qk_mul([_half(q), _half(k.transpose(2, 3))]) / math.sqrt(self.seq_len * self.d_tensor)
        A = self.softmax(self.hardmard_product([self.mask, score]) / self.tau)
        self.wgt = A
        if capture_structural:
            self._captured_A = A
        return self.mul([_half(A), _half(v)])

    def _conv_lrp_capture(self, x, mix=None):
        b = x.shape[0]
        k = self.kernel()                                    # (H, V_src, V_tgt, K, K)
        if self.n_basis:
            if mix is None:
                raise ValueError("lag_basis > 0 requires per-sample mixture weights `mix`.")
            d = self.kernel(self.D)
            k_eff = k.unsqueeze(0) + torch.einsum("brhxy,rhxyuv->bhxyuv", mix, d)
        else:
            k_eff = k.unsqueeze(0).expand(b, *k.shape)

        # Embed causal 1/base normalization and pair shift directly into effective kernel kappa_tilde
        k_eff = (k_eff / self.base).clone()
        m = self.shift_mask(x.device)
        sub = k_eff[:, :, m].roll(1, dims=3)                 # shift output step u forward by +1
        sub[:, :, :, 0, :] = 0.0
        k_eff[:, :, m] = sub

        # Detached per-sample leaf enables exact single-pass gradient wrt kappa_tilde^(l)
        kappa_tilde = k_eff.detach().requires_grad_(True)
        self._captured_kappa = kappa_tilde
        self.wgt = kappa_tilde
        return torch.einsum("bhxyuv,bxvf->bhxyuf", kappa_tilde, x)

    def _ln_lrp(self, x):
        mu = x.mean(dim=-1, keepdim=True)
        sd = torch.sqrt(((x - mu) ** 2).mean(dim=-1, keepdim=True) + self.eps).detach()
        y = (x - mu) / sd
        return y * self.weight + self.bias if self.elementwise_affine else y

    def _tn_lrp(self, x):
        cnt = torch.arange(1, x.shape[-2] + 1, device=x.device, dtype=x.dtype).view(-1, 1) * x.shape[-1]
        ms = (x * x).sum(dim=-1, keepdim=True).cumsum(dim=-2) / cnt
        if self.kind == "layernorm":
            mu = x.sum(dim=-1, keepdim=True).cumsum(dim=-2) / cnt
            sd = torch.sqrt((ms - mu * mu).clamp_min(0.0) + self.eps).detach()
            y = (x - mu) / sd
        else:
            sd = torch.sqrt(ms + self.eps).detach()
            y = x / sd
        y = y * self.weight
        return y + self.bias if self.bias is not None else y

    MultiVariateCausalAttention.forward = _att_lrp
    if capture_structural:
        CausalConv.forward = _conv_lrp_capture
    L.LayerNorm.forward = _ln_lrp
    L.TimeNorm.forward = _tn_lrp
    try:
        yield
    finally:
        MultiVariateCausalAttention.forward = att_orig
        CausalConv.forward = conv_orig
        L.LayerNorm.forward = ln_orig
        L.TimeNorm.forward = tn_orig


def extract_optimal_lag(
    lag_response: np.ndarray,
    min_lag: int = 1,
    exclude_oldest: int = 0,
    positive_only: bool = True,
) -> np.ndarray:
    """Extract optimal response lag tau* along the last axis (index tau = 0..K-1).

    Args:
        lag_response: Distributed-lag response array of shape ``(..., K)`` ordered from
            ``tau = 0`` (terminal step ``K - 1``) to ``tau = K - 1`` (oldest step ``0``).
        min_lag: Minimum lag searched (1 for monthly delayed memory; 0 for daily tasks
            including same-day response or past-only windows).
        exclude_oldest: Number of oldest boundary lags excluded from the peak search.
        positive_only: If True, returns -1 where all searched lags have response <= 0.

    Returns:
        Integer array of shape ``(...)`` containing optimal lag indices (or -1 if invalid).
    """
    arr = np.asarray(lag_response, dtype=np.float64)
    n_lags = arr.shape[-1]
    n_search = max(min_lag + 1, n_lags - max(0, int(exclude_oldest)))
    sub = arr[..., min_lag:n_search]
    sub_clean = np.where(np.isfinite(sub), sub, -np.inf)
    idx = np.argmax(sub_clean, axis=-1)
    top = np.take_along_axis(sub_clean, idx[..., None], axis=-1)[..., 0]
    if positive_only:
        return np.where(top > 0.0, idx + min_lag, -1).astype(np.int16)
    return np.where(np.isfinite(top), idx + min_lag, -1).astype(np.int16)


def extract_com_lag(
    lag_curve: np.ndarray,
    min_lag: int = 1,
    exclude_oldest: int = 0,
) -> np.ndarray:
    """Compute center-of-mass (COM) lag over positive weights in ``min_lag .. n_search-1``."""
    arr = np.asarray(lag_curve, dtype=np.float64)
    n_lags = arr.shape[-1]
    n_search = max(min_lag + 1, n_lags - max(0, int(exclude_oldest)))
    w = np.clip(np.where(np.isfinite(arr[..., min_lag:n_search]), arr[..., min_lag:n_search], 0.0), 0.0, None)
    lags = np.arange(min_lag, n_search, dtype=np.float64)
    denom = w.sum(axis=-1)
    num = (w * lags).sum(axis=-1)
    return np.where(denom > 1e-12, num / np.maximum(denom, 1e-12), np.nan)


def _group_mean(tensor: torch.Tensor, gid: torch.Tensor, n_groups: int) -> torch.Tensor:
    cnt = torch.bincount(gid, minlength=n_groups).clamp_min(1).to(tensor.dtype)
    acc = torch.zeros((n_groups,) + tensor.shape[1:], device=tensor.device, dtype=tensor.dtype)
    acc.index_add_(0, gid, tensor)
    return acc / cnt.view(-1, *([1] * (tensor.dim() - 1)))


def _normalize_external_shares(
    values: np.ndarray,
    target_idx: int,
    eps: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray]:
    """Normalize non-target (j != q) driver quantities to unit-sum shares and dominant driver."""
    v = np.array(values, dtype=np.float64, copy=True)
    v[..., target_idx] = 0.0
    v = np.where(np.isfinite(v), np.maximum(v, 0.0), 0.0)
    tot = v.sum(axis=-1, keepdims=True)
    shares = v / (tot + eps)
    dom = np.where(tot[..., 0] > eps, np.argmax(shares, axis=-1), -1).astype(np.int16)
    return shares, dom


def _compute_condition_modulation(
    signal: torch.Tensor,
    aux_target_step: torch.Tensor,
    gid: torch.Tensor,
    n_groups: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Within-unit correlation & relative sensitivity slope per +1 SD of each dynamic condition.

    Args:
        signal: Window-level per-driver sensitivity or signed relevance ``(N, V)``.
        aux_target_step: Dynamic conditions at the terminal window step ``(N, A)``.
        gid: Spatial unit index per window ``(N,)`` in ``0..n_groups-1``.
        n_groups: Total number of spatial units ``P``.

    Returns:
        ``mod_r``: Within-unit Pearson correlation ``(P, V, A)``.
        ``mod_rel``: Relative sensitivity change per +1 SD of condition ``(P, V, A)``.
    """
    s_mean = _group_mean(signal, gid, n_groups)                      # (P, V)
    a_mean = _group_mean(aux_target_step, gid, n_groups)             # (P, A)
    ds = signal - s_mean[gid]                                        # (N, V)
    da = aux_target_step - a_mean[gid]                               # (N, A)

    cov = _group_mean(ds[:, :, None] * da[:, None, :], gid, n_groups)
    var_s = _group_mean(ds * ds, gid, n_groups).clamp_min(0.0)
    var_a = _group_mean(da * da, gid, n_groups).clamp_min(0.0)

    denom_r = torch.sqrt(var_s[:, :, None] * var_a[:, None, :])
    mod_r = torch.where(denom_r > 1e-12, cov / denom_r.clamp_min(1e-12), torch.full_like(cov, float("nan")))

    sd_a = torch.sqrt(var_a)[:, None, :]
    denom_rel = sd_a * s_mean.abs()[:, :, None]
    mod_rel = torch.where(denom_rel > 1e-12, cov / denom_rel.clamp_min(1e-12), torch.full_like(cov, float("nan")))
    return mod_r.cpu().numpy(), mod_rel.cpu().numpy()


def compute_attnlrp_and_lag(
    model: torch.nn.Module,
    x: torch.Tensor,
    target_idx: int = -1,
    lat: Optional[torch.Tensor] = None,
    lon: Optional[torch.Tensor] = None,
    aux: Optional[torch.Tensor] = None,
    static: Optional[torch.Tensor] = None,
    unit_ids: Optional[torch.Tensor] = None,
    batch_size: int = 128,
    min_lag: int = 1,
    exclude_oldest: int = 0,
    positive_only_lag: bool = True,
    regional_target_sd: Optional[float] = None,
    eps: float = 1e-12,
    include_ig_crosscheck: bool = False,
    ig_steps: int = 8,
) -> Dict[str, np.ndarray]:
    """Run unified single-pass distributed-lag causal attribution.

    Executes ONE reference-calibrated AttnLRP backward pass per minibatch, simultaneously
    collecting input-side relevance and layerwise internal attention/lag-kernel
    relevances, then fusing them via parameter-free geometric gating to produce
    strictly energy-conserving causal strengths and distributed-lag curves.

    Returned dictionary keys (P = units, V = core channels, K = window length,
    N = windows, A = dynamic conditions):
      - **Unified fused primary outputs**:
          ``driver_share`` (P, V), ``strength`` (P, V), ``dominant_driver`` (P,),
          ``lag_dist`` (P, V, K), ``lag_response`` (P, V, K),
          ``optimal_lag`` (P, V), ``com_lag`` (P, V).
          Conservation: ``sum_{j!=q} strength[p, j] == sum_{k!=q} strength_in[p, k]``
          and ``sum_{tau} lag_response[p, j, tau] == strength[p, j]``.
      - **Input-side reference-calibrated AttnLRP**:
          ``strength_in`` (P, V), ``driver_share_in`` (P, V), ``dominant_driver_in`` (P,),
          ``lag_spectrum_in`` (P, V, K), ``lag_dist_in`` (P, V, K), ``optimal_lag_in`` (P, V),
          ``rank_abs_lrp`` (P, V), ``lag_polarity`` (P, V, K),
          ``window_relevance_signed`` (N, V), ``window_relevance_lag_signed`` (N, V, K),
          ``window_sensitivity_abs`` (N, V), ``window_sensitivity_signed`` (N, V, K).
      - **Structural-side persistence (attention, LAC kernels, and LagHead)**:
          ``r_a_bar`` (P, V), ``r_k_pair`` (P, V), ``driver_share_str`` (P, V),
          ``driver_share_enc`` (P, V), ``lag_spectrum_ker`` (P, V, K),
          ``lag_dist_ker`` (P, V, K), ``optimal_lag_ker`` (P, V),
          ``path_weight_enc`` (P,), ``path_weight_lh`` (P,).
      - **Explicit LagHead & dynamic condition modulation (from same pass)**:
          ``lag_head_response`` (P, V-1, L), ``lag_head_curve`` (P, V-1, L),
          ``optimal_lag_head`` (P, V-1), ``modulation_r`` (P, V, A),
          ``modulation_rel`` (P, V, A), ``modulation_signed_r`` (P, V, A), ``cat_weights`` (P, A).
      - **Optional secondary Integrated Gradients cross-check (off by default)**:
          ``strength_ig``, ``driver_share_ig``, ``dominant_driver_ig`` if
          ``include_ig_crosscheck=True``.
    """
    model.eval()
    device = next(model.parameters()).device
    x_in = x[..., None] if x.ndim == 3 else x
    aux_in = aux[..., None] if (aux is not None and aux.ndim == 3) else aux
    N, K, V = int(x_in.shape[0]), int(x_in.shape[1]), int(x_in.shape[2])
    tgt = target_idx if target_idx >= 0 else V + target_idx
    n_layers = len(model.encoder.layers)

    if unit_ids is None:
        gid_all = torch.zeros(N, dtype=torch.long)
        n_groups = 1
    else:
        uniq, inv = torch.unique(unit_ids.cpu().long(), sorted=True, return_inverse=True)
        gid_all = inv
        n_groups = int(len(uniq))

    # Per-unit valid window counts n_p, period mean xbar_{p,j}, and regional target SD sigma_q
    x_cpu = x_in[..., 0].detach().cpu().float()                                  # (N, K, V)
    n_p = torch.bincount(gid_all, minlength=n_groups).clamp_min(1).double()      # (P,)
    xbar = _group_mean(x_cpu.mean(dim=1), gid_all, n_groups)                     # (P, V)
    x_var = _group_mean(((x_cpu - xbar[gid_all, None, :]) ** 2).mean(dim=1), gid_all, n_groups)
    sd_unit = torch.sqrt(x_var.clamp_min(0.0))                                   # (P, V)
    if regional_target_sd is None:
        tgt_sd_vals = sd_unit[:, tgt]
        pos_sd = tgt_sd_vals[tgt_sd_vals > 1e-8]
        sigma_q = float(torch.median(pos_sd).item()) if pos_sd.numel() > 0 else 1.0
    else:
        sigma_q = max(float(regional_target_sd), 1e-8)

    # Streaming per-unit accumulators for input-side and structural-side attribution
    has_lh = model.lag_head is not None
    sum_R2 = torch.zeros((n_groups, V), dtype=torch.float64)                     # sum_t (R_{j->q}^{(p,t)})^2
    sum_rho2 = torch.zeros((n_groups, V, K), dtype=torch.float64)                # sum_t (rho_{j->q}^{(p,t)}(tau))^2
    sum_abs_rho = torch.zeros((n_groups, V), dtype=torch.float64)                # sum_t sum_tau |rho|
    sum_eta = torch.zeros((n_groups, V, K), dtype=torch.float64)                 # sum_t eta_{j->q}^{(p,t)}(tau)
    sum_RA = torch.zeros((n_layers, n_groups, V), dtype=torch.float64)           # sum_t mean_h R_{A,b}^{(l,q)}
    sum_RK = torch.zeros((n_layers, n_groups, V, K, K), dtype=torch.float32)     # sum_t mean_h R_{K,b}^{(l,q)}
    sum_Rbeta = torch.zeros((n_groups, V, K), dtype=torch.float64)               # sum_t R_{beta,b}^{(q)}(j, tau)

    # Parallel path target predictions (for parameter-free path-energy weighting)
    y_enc_all = np.empty(N, dtype=np.float64)
    y_lh_all = np.zeros(N, dtype=np.float64)

    # Window-level signed & sensitivity trajectories (for polarity, modulation & dynamic gate checks)
    win_rel_signed = np.empty((N, V), dtype=np.float32)
    win_rel_lag_signed = np.empty((N, V, K), dtype=np.float32)
    win_sens_abs = np.empty((N, V), dtype=np.float32)
    win_sens_signed = np.empty((N, V, K), dtype=np.float32)
    beta_list = []
    cat_w_list = []

    set_relprop_recording(False)
    with attnlrp_rules(capture_structural=True):
        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            xb = x_in[start:end].to(device=device, dtype=torch.float32)
            lat_b = lat[start:end].to(device=device, dtype=torch.float32) if lat is not None else None
            lon_b = lon[start:end].to(device=device, dtype=torch.float32) if lon is not None else None
            aux_b = aux_in[start:end].to(device=device, dtype=torch.float32) if aux_in is not None else None
            st_b = static[start:end].to(device=device, dtype=torch.float32) if static is not None else None
            gid_b = gid_all[start:end]

            # Single forward + single reference-calibrated LRP backward pass
            xa = xb.detach().clone().requires_grad_(True)
            out = model(xa, lat_b if model.use_geo else None, lon_b if model.use_geo else None, aux_b, st_b)

            # Target isolation via binary mask Omega^(q): psi_b^(q) = sum(Omega^(q) * Yhat_b)
            psi_sum = out[:, :, tgt, :].sum()

            a_tensors = [lay.attention.attention._captured_A for lay in model.encoder.layers]
            k_tensors = [lay.attention.Wv._captured_kappa for lay in model.encoder.layers]
            grads = torch.autograd.grad(psi_sum, [xa] + a_tensors + k_tensors, allow_unused=True)

            # --- Input-side reference-calibrated AttnLRP (aligned to lag tau = 0..K-1) ---
            # Flip time axis so index tau=0 corresponds to newest step K-1 and tau=K-1 to oldest step 0
            eta_b = grads[0].detach()[..., 0].flip(1).permute(0, 2, 1).cpu().float()    # (B, V, K)
            x_lag_b = x_cpu[start:end].flip(1).permute(0, 2, 1)                         # (B, V, K)
            dx_b = x_lag_b - xbar[gid_b][:, :, None]                                    # (B, V, K)
            rho_b = dx_b * eta_b                                                        # (B, V, K)
            R_b = rho_b.sum(dim=-1)                                                     # (B, V)

            sum_R2.index_add_(0, gid_b, (R_b.double() ** 2))
            sum_rho2.index_add_(0, gid_b, (rho_b.double() ** 2))
            sum_abs_rho.index_add_(0, gid_b, rho_b.abs().sum(dim=-1).double())
            sum_eta.index_add_(0, gid_b, eta_b.double())

            win_rel_signed[start:end] = R_b.numpy()
            win_rel_lag_signed[start:end] = rho_b.numpy()
            win_sens_abs[start:end] = eta_b.abs().sum(dim=-1).numpy()
            win_sens_signed[start:end] = eta_b.numpy()

            # --- Same-pass internal attention A^(l) and lag kernel kappa_tilde^(l) ---
            g_a_list = grads[1 : 1 + n_layers]
            g_k_list = grads[1 + n_layers :]
            for li in range(n_layers):
                # Attention A_b^(l) has shape (B, H, V_tgt, V_src) -> slice target q to get (B, H, V_src)
                A_l = a_tensors[li].detach()[:, :, tgt, :]
                gA_l = g_a_list[li].detach()[:, :, tgt, :] if g_a_list[li] is not None else torch.zeros_like(A_l)
                # Positive gradient-modulated AttnLRP relevance: [Rel(A|q) * |dpsi/dA|]_+
                rel_A = A_l * gA_l
                RA_b = (rel_A * gA_l.abs()).clamp_min(0.0).mean(dim=1).cpu().double()   # (B, V)
                sum_RA[li].index_add_(0, gid_b, RA_b)

                # Shift-aligned lag kernel kappa_tilde_b^(l) has shape (B, H, V_src, V_tgt, K_u, K_v)
                K_l = k_tensors[li].detach()[:, :, :, tgt, :, :]                        # (B, H, V_src, K_u, K_v)
                gK_l = (
                    g_k_list[li].detach()[:, :, :, tgt, :, :]
                    if g_k_list[li] is not None
                    else torch.zeros_like(K_l)
                )
                rel_K = K_l * gK_l
                RK_b = (rel_K * gK_l.abs()).clamp_min(0.0).mean(dim=1).cpu().float()    # (B, V, K, K)
                sum_RK[li].index_add_(0, gid_b, RK_b)

            if has_lh and model.lag_head.last is not None:
                beta_b = model.lag_head.last.detach().cpu()
                beta_list.append(beta_b)
                beta_d = beta_b.double()                                                 # (B, C, Lh)
                C_lh, L_lh = int(beta_d.shape[1]), int(beta_d.shape[2])
                xd_b = x_cpu[start:end, :, :C_lh].double()                               # (B, K, C)
                lagged_b = xd_b.flip(1)[:, :L_lh].permute(0, 2, 1)                       # (B, C, Lh), tau = 0..Lh-1
                if model.lag_head.anchor == "zero":
                    anom_b = lagged_b - model.lag_head.x_ref.detach().cpu().double()[None, :, None]
                else:
                    anom_b = lagged_b - xd_b.mean(dim=1).unsqueeze(-1)
                # Same-pass LagHead structural kernel relevance: |Rel(beta|q)| * |dpsi/dbeta|
                r_beta_b = (beta_d * anom_b).abs() * anom_b.abs()                        # (B, C, Lh)
                r_beta_pad = torch.zeros((end - start, V, K), dtype=torch.float64)
                r_beta_pad[:, :C_lh, :L_lh] = r_beta_b
                sum_Rbeta.index_add_(0, gid_b, r_beta_pad)
                h_b = (beta_d * anom_b).sum(dim=(1, 2)).numpy()
                y_lh_all[start:end] = h_b
                y_enc_all[start:end] = out[:, 0, tgt, 0].detach().cpu().numpy() - h_b
            else:
                y_enc_all[start:end] = out[:, 0, tgt, 0].detach().cpu().numpy()
            if (
                model.encoder.has_cond
                and getattr(model.encoder.aux_fusion, "has_aux", False)
                and model.encoder.aux_fusion.aux_encoder.last_weights is not None
            ):
                cat_w_list.append(model.encoder.aux_fusion.aux_encoder.last_weights.cpu())

            # Release temporary references captured on modules
            for lay in model.encoder.layers:
                lay.attention.attention._captured_A = None
                lay.attention.Wv._captured_kappa = None

    # =========================================================================
    # Input-Side Strengths, Shares, and Normalized Lag Spectrum
    # =========================================================================
    A_in = (torch.sqrt((sum_R2 / n_p[:, None]).clamp_min(0.0)) / sigma_q).numpy()                  # (P, V)
    a_in = (torch.sqrt((sum_rho2 / n_p[:, None, None]).clamp_min(0.0)) / sigma_q).numpy()          # (P, V, K)
    rank_abs_lrp = (sum_abs_rho / n_p[:, None]).numpy()                                            # (P, V)
    lag_polarity = (sum_eta / n_p[:, None, None]).numpy()                                          # (P, V, K)

    share_in, dom_in = _normalize_external_shares(A_in, tgt, eps=eps)
    a_hat_in = a_in / (a_in.sum(axis=-1, keepdims=True) + eps)                                     # (P, V, K)

    # =========================================================================
    # Structural-Side Window-Mean & Cross-Layer Log-Domain Geometric Persistence
    # =========================================================================
    R_A_layers = sum_RA / n_p[None, :, None]                                                       # (L, P, V)
    R_A_bar = torch.exp(torch.log(R_A_layers.clamp_min(0.0) + eps).mean(dim=0)).numpy()            # (P, V)

    # Build exact structural support mask per layer for shift-aligned causal kernels:
    # - Unshifted pairs (j, q): lower-triangular u >= v (includes lag tau = 0).
    # - Shifted pairs (j, q): strictly lower-triangular u > v (lag tau >= 1).
    # Averaging log(R_K + eps) over structurally active layers is bit-identical to
    # (prod_{l=1}^L (R_K^(l) + eps))^(1/L) for every delayed lag tau >= 1, while
    # preserving Layer-1 instantaneous tau = 0 support (daily tasks / past-only windows).
    u_idx = torch.arange(K)[:, None]
    v_idx = torch.arange(K)[None, :]
    tril_eq = (u_idx >= v_idx)                                                                     # (K, K)
    tril_gt = (u_idx > v_idx)                                                                      # (K, K)
    valid_mask = torch.zeros((n_layers, V, K, K), dtype=torch.float64)
    for li, lay in enumerate(model.encoder.layers):
        m_col = lay.attention.Wv.shift_mask(torch.device("cpu"))[:, tgt]                           # (V,)
        for j in range(V):
            valid_mask[li, j] = tril_gt.double() if bool(m_col[j]) else tril_eq.double()

    R_K_layers = sum_RK.double() / n_p[None, :, None, None, None]                                  # (L, P, V, K, K)
    log_RK = torch.log(R_K_layers.clamp_min(0.0) + eps)
    w_mask = valid_mask[:, None, :, :, :]                                                          # (L, 1, V, K, K)
    w_cnt = w_mask.sum(dim=0)                                                                      # (1, V, K, K)
    R_K_bar_t = torch.where(
        w_cnt > 0.0,
        torch.exp((log_RK * w_mask).sum(dim=0) / w_cnt.clamp_min(1.0)),
        torch.zeros((n_groups, V, K, K), dtype=torch.float64),
    )                                                                                              # (P, V, K, K)

    # Lower-triangular pair persistence mean & terminal-row lag spectrum r^{enc}_{j->q}(p, tau)
    n_tril = float(K * (K + 1)) / 2.0
    R_K_pair = (R_K_bar_t * tril_eq.double()[None, None, :, :]).sum(dim=(-2, -1)).numpy() / n_tril # (P, V)
    # Terminal row u = K - 1 flipped along v so index tau = 0..K-1 equals (K-1, K-1-tau)
    r_ker_enc = R_K_bar_t[:, :, K - 1, :].flip(-1).numpy()                                         # (P, V, K)

    # Structural-side scale alignment (j != q): Encoder branch
    R_A_hat, _ = _normalize_external_shares(R_A_bar, tgt, eps=eps)
    R_K_hat, _ = _normalize_external_shares(R_K_pair, tgt, eps=eps)
    share_enc = 0.5 * (R_A_hat + R_K_hat)
    share_enc[:, tgt] = 0.0
    r_hat_enc = r_ker_enc / (r_ker_enc.sum(axis=-1, keepdims=True) + eps)                          # (P, V, K)

    # Parameter-free unification with LagHead kernel beta (when active; exact identity when LagHead=0)
    if has_lh and beta_list:
        r_beta = (sum_Rbeta / n_p[:, None, None]).numpy()                                          # (P, V, K)
        r_beta[:, tgt, :] = 0.0
        r_beta_pair = r_beta.sum(axis=-1)                                                          # (P, V)
        share_lh, _ = _normalize_external_shares(r_beta_pair, tgt, eps=eps)
        r_hat_lh = r_beta / (r_beta.sum(axis=-1, keepdims=True) + eps)                             # (P, V, K)

        # Data-determined parallel path energy weights from Yhat_q = Yhat_q^enc + Yhat_q^lh
        E_enc = np.zeros(n_groups, dtype=np.float64)
        E_lh = np.zeros(n_groups, dtype=np.float64)
        gid_np = gid_all.numpy()
        for p_i in range(n_groups):
            m_p = gid_np == p_i
            s_e = float(np.std(y_enc_all[m_p]))
            s_l = float(np.std(y_lh_all[m_p]))
            if s_e + s_l <= eps:
                s_e = float(np.sqrt(np.mean(y_enc_all[m_p] ** 2)))
                s_l = float(np.sqrt(np.mean(y_lh_all[m_p] ** 2)))
            E_enc[p_i] = s_e
            E_lh[p_i] = s_l
        w_enc = (E_enc / (E_enc + E_lh + eps))[:, None]                                            # (P, 1)
        w_lh = (E_lh / (E_enc + E_lh + eps))[:, None]                                              # (P, 1)

        share_str = w_enc * share_enc + w_lh * share_lh
        share_str[:, tgt] = 0.0
        r_ker = w_enc[:, :, None] * r_hat_enc + w_lh[:, :, None] * r_hat_lh
        r_hat_ker = r_ker / (r_ker.sum(axis=-1, keepdims=True) + eps)
    else:
        share_str = share_enc
        r_ker = r_ker_enc
        r_hat_ker = r_hat_enc
        w_enc = np.ones((n_groups, 1), dtype=np.float64)
        w_lh = np.zeros((n_groups, 1), dtype=np.float64)

    # =========================================================================
    # Parameter-Free Geometric (AND) Fusion with Exact Conservation
    # =========================================================================
    geom_share = np.sqrt(np.maximum(share_in * share_str, 0.0))
    geom_share[:, tgt] = 0.0
    share_fused = geom_share / (geom_share.sum(axis=-1, keepdims=True) + eps)                      # (P, V)
    dom_fused = np.where(
        geom_share.sum(axis=-1) > eps, np.argmax(share_fused, axis=-1), -1
    ).astype(np.int16)

    # Total input-side physical energy sum_{k != q} A_{k->q}^in(p)
    A_in_ext = np.array(A_in, dtype=np.float64, copy=True)
    A_in_ext[:, tgt] = 0.0
    total_energy = A_in_ext.sum(axis=-1, keepdims=True)                                            # (P, 1)
    A_fused = total_energy * share_fused                                                           # (P, V)

    # Fused unit lag distribution r_tilde_{j->q}(p, tau) and absolute distributed-lag curve r_{j->q}(p, tau)
    geom_lag = np.sqrt(np.maximum(a_hat_in * r_hat_ker, 0.0))
    r_tilde = geom_lag / (geom_lag.sum(axis=-1, keepdims=True) + eps)                              # (P, V, K)
    r_dist = A_fused[:, :, None] * r_tilde                                                         # (P, V, K)

    # =========================================================================
    # Optimal Response Lag & Center-of-Mass Lag Extraction
    # =========================================================================
    opt_lag = extract_optimal_lag(r_dist, min_lag=min_lag, exclude_oldest=exclude_oldest, positive_only=positive_only_lag)
    opt_lag_in = extract_optimal_lag(a_in, min_lag=min_lag, exclude_oldest=exclude_oldest, positive_only=positive_only_lag)
    opt_lag_ker = extract_optimal_lag(r_ker, min_lag=min_lag, exclude_oldest=exclude_oldest, positive_only=positive_only_lag)
    com_lag = extract_com_lag(r_tilde, min_lag=min_lag, exclude_oldest=exclude_oldest)

    results: Dict[str, np.ndarray] = {
        # Unified fused primary outputs
        "driver_share": share_fused,
        "strength": A_fused,
        "dominant_driver": dom_fused,
        "lag_dist": r_tilde,
        "lag_response": r_dist,
        "optimal_lag": opt_lag,
        "com_lag": com_lag,
        # Input-side outputs
        "strength_in": A_in,
        "driver_share_in": share_in,
        "dominant_driver_in": dom_in,
        "lag_spectrum_in": a_in,
        "lag_dist_in": a_hat_in,
        "optimal_lag_in": opt_lag_in,
        "rank_abs_lrp": rank_abs_lrp,
        "lag_polarity": lag_polarity,
        "window_relevance_signed": win_rel_signed,
        "window_relevance_lag_signed": win_rel_lag_signed,
        "window_sensitivity_abs": win_sens_abs,
        "window_sensitivity_signed": win_sens_signed,
        # Structural-side outputs
        "r_a_bar": R_A_bar,
        "r_k_pair": R_K_pair,
        "driver_share_str": share_str,
        "driver_share_enc": share_enc,
        "lag_spectrum_ker": r_ker,
        "lag_dist_ker": r_hat_ker,
        "optimal_lag_ker": opt_lag_ker,
        "path_weight_enc": w_enc[:, 0],
        "path_weight_lh": w_lh[:, 0],
    }

    # Explicit LagHead distributed-lag curves (captured for free from the same forward pass)
    if beta_list:
        beta_all = torch.cat(beta_list, dim=0)                                                     # (N, V-1, L)
        scale_drv = (sd_unit[:, : V - 1] / sigma_q)[:, :, None]
        lh_resp = (_group_mean(beta_all, gid_all, n_groups) * scale_drv).numpy()
        lh_curve = (_group_mean(beta_all.abs(), gid_all, n_groups) * scale_drv).numpy()
        results["lag_head_response"] = lh_resp
        results["lag_head_curve"] = lh_curve
        results["optimal_lag_head"] = extract_optimal_lag(
            lh_resp, min_lag=min_lag, exclude_oldest=exclude_oldest, positive_only=positive_only_lag
        )

    # Dynamic environmental condition modulation & CAT weights (zero extra backward passes)
    if aux_in is not None and aux_in.shape[2] > 0:
        aux_t = aux_in[:, -1, :, 0].detach().cpu().float()
        mod_r, mod_rel = _compute_condition_modulation(
            torch.from_numpy(win_sens_abs), aux_t, gid_all, n_groups
        )
        mod_signed_r, _ = _compute_condition_modulation(
            torch.from_numpy(win_rel_signed), aux_t, gid_all, n_groups
        )
        results["modulation_r"] = mod_r
        results["modulation_rel"] = mod_rel
        results["modulation_signed_r"] = mod_signed_r
    if cat_w_list:
        cat_all = torch.cat(cat_w_list, dim=0)
        results["cat_weights"] = _group_mean(cat_all, gid_all, n_groups).numpy()

    # Optional secondary Integrated Gradients (IG) cross-check (off by default; AttnLRP is primary)
    if include_ig_crosscheck:
        ig_out = compute_ig_crosscheck(
            model=model,
            x=x_in,
            target_idx=tgt,
            lat=lat,
            lon=lon,
            aux=aux_in,
            static=static,
            unit_ids=unit_ids,
            steps=ig_steps,
            batch_size=batch_size,
            regional_target_sd=sigma_q,
            eps=eps,
        )
        results.update(ig_out)

    return results


# Descriptive alias for unified distributed-lag attribution
compute_distributed_lag_attribution = compute_attnlrp_and_lag


def compute_ig_crosscheck(
    model: torch.nn.Module,
    x: torch.Tensor,
    target_idx: int = -1,
    lat: Optional[torch.Tensor] = None,
    lon: Optional[torch.Tensor] = None,
    aux: Optional[torch.Tensor] = None,
    static: Optional[torch.Tensor] = None,
    unit_ids: Optional[torch.Tensor] = None,
    steps: int = 8,
    batch_size: int = 256,
    regional_target_sd: Optional[float] = None,
    eps: float = 1e-12,
) -> Dict[str, np.ndarray]:
    """Optional secondary cross-check: Integrated Gradients (Sundararajan et al., 2017).

    Note:
        The unified single-pass AttnLRP + structural distributed-lag operator
        (`compute_attnlrp_and_lag`) is the primary attribution method. This
        midpoint-rule Integrated Gradients routine is provided strictly as an
        optional secondary consistency check against the same per-unit period-mean
        baseline reference.
    """
    model.eval()
    device = next(model.parameters()).device
    x_in = x[..., None] if x.ndim == 3 else x
    aux_in = aux[..., None] if (aux is not None and aux.ndim == 3) else aux
    N, _, V = int(x_in.shape[0]), int(x_in.shape[1]), int(x_in.shape[2])
    tgt = target_idx if target_idx >= 0 else V + target_idx

    if unit_ids is None:
        gid_all = torch.zeros(N, dtype=torch.long)
        n_groups = 1
    else:
        uniq, inv = torch.unique(unit_ids.cpu().long(), sorted=True, return_inverse=True)
        gid_all = inv
        n_groups = int(len(uniq))

    x_cpu = x_in[..., 0].detach().cpu().float()
    xbar = _group_mean(x_cpu.mean(dim=1), gid_all, n_groups)
    x_var = _group_mean(((x_cpu - xbar[gid_all, None, :]) ** 2).mean(dim=1), gid_all, n_groups)
    sd_unit = torch.sqrt(x_var.clamp_min(0.0))
    if regional_target_sd is None:
        tgt_sd_vals = sd_unit[:, tgt]
        pos_sd = tgt_sd_vals[tgt_sd_vals > 1e-8]
        sigma_q = float(torch.median(pos_sd).item()) if pos_sd.numel() > 0 else 1.0
    else:
        sigma_q = max(float(regional_target_sd), 1e-8)

    alphas = ((torch.arange(steps, dtype=torch.float64) + 0.5) / steps).tolist()
    g_ig_list = []
    set_relprop_recording(False)
    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        xb = x_in[start:end, :, :, 0].to(device=device, dtype=torch.float32)
        ref_b = xbar[gid_all[start:end]].to(device=device, dtype=torch.float32)
        lat_b = lat[start:end].to(device=device, dtype=torch.float32) if lat is not None else None
        lon_b = lon[start:end].to(device=device, dtype=torch.float32) if lon is not None else None
        aux_b = aux_in[start:end].to(device=device, dtype=torch.float32) if aux_in is not None else None
        st_b = static[start:end].to(device=device, dtype=torch.float32) if static is not None else None

        move = torch.ones(V, device=device, dtype=xb.dtype)
        move[tgt] = 0.0
        delta = (xb - ref_b[:, None, :]) * move
        g_acc = torch.zeros_like(xb)
        for alpha in alphas:
            xa = (xb - (1.0 - alpha) * delta)[..., None].detach().requires_grad_(True)
            out = model(xa, lat_b if model.use_geo else None, lon_b if model.use_geo else None, aux_b, st_b)
            g_acc += torch.autograd.grad(out[:, :, tgt, :].sum(), xa)[0].detach()[..., 0]
        g_ig_list.append((g_acc / steps).cpu())

    g_ig_all = torch.cat(g_ig_list, dim=0)
    rel_win = ((x_cpu - xbar[gid_all, None, :]) * g_ig_all).sum(dim=1)
    strength_ig = (torch.sqrt(_group_mean(rel_win * rel_win, gid_all, n_groups).clamp_min(0.0)) / sigma_q).numpy()
    driver_share_ig, dom_ig = _normalize_external_shares(strength_ig, tgt, eps=eps)
    return {
        "strength_ig": strength_ig,
        "driver_share_ig": driver_share_ig,
        "dominant_driver_ig": dom_ig,
    }
