"""General-purpose time-series preprocessing, scaling, sliding windows, and leakage checks.

Implements strictly train-only preprocessing for multivariate time series:
  - Train-only pixelwise monthly climatology and linear trend removal.
  - Train-only min-max scaling to [0.1, 1.0] (Earth observations) or z-score scaling
    (controlled dynamical benchmarks such as Lorenz-96).
  - Sliding-window assembly for multi-site / gridded arrays ``(N_units, T, V)``.
  - Deterministic zero-target-leakage verification at the target output step.
"""

from typing import Dict, Optional, Tuple

import numpy as np
import torch


class MinMaxScaler:
    """Feature-wise min-max scaler mapping training extrema to [low, high] (default [0.1, 1.0])."""

    def __init__(self, low: float = 0.1, high: float = 1.0):
        self.low = float(low)
        self.high = float(high)
        self.vmin: Optional[np.ndarray] = None
        self.vmax: Optional[np.ndarray] = None

    def fit(self, arr: np.ndarray) -> "MinMaxScaler":
        flat = arr.reshape(-1, arr.shape[-1])
        self.vmin = np.nanmin(flat, axis=0).astype(np.float32)
        self.vmax = np.nanmax(flat, axis=0).astype(np.float32)
        return self

    def transform(self, arr: np.ndarray) -> np.ndarray:
        span = np.maximum(self.vmax - self.vmin, 1e-8)
        scaled = (arr - self.vmin) / span
        return (self.low + scaled * (self.high - self.low)).astype(np.float32)

    def inverse(self, arr: np.ndarray, idx: Optional[int] = None) -> np.ndarray:
        if idx is None:
            vmin, vmax = self.vmin, self.vmax
        else:
            vmin, vmax = float(self.vmin[idx]), float(self.vmax[idx])
        span = np.maximum(vmax - vmin, 1e-8)
        return (vmin + ((arr - self.low) / (self.high - self.low)) * span).astype(np.float32)

    def to_dict(self) -> Dict[str, object]:
        return {
            "kind": "minmax",
            "low": self.low,
            "high": self.high,
            "vmin": None if self.vmin is None else self.vmin.tolist(),
            "vmax": None if self.vmax is None else self.vmax.tolist(),
        }

    @classmethod
    def from_dict(cls, state: Dict[str, object]) -> "MinMaxScaler":
        sc = cls(low=float(state["low"]), high=float(state["high"]))
        sc.vmin = None if state["vmin"] is None else np.asarray(state["vmin"], dtype=np.float32)
        sc.vmax = None if state["vmax"] is None else np.asarray(state["vmax"], dtype=np.float32)
        return sc


class ZScoreScaler:
    """Feature-wise zero-mean, unit-variance standardization fitted strictly on training data."""

    def __init__(self):
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None

    def fit(self, arr: np.ndarray) -> "ZScoreScaler":
        flat = arr.reshape(-1, arr.shape[-1])
        self.mean = np.nanmean(flat, axis=0).astype(np.float32)
        self.std = np.maximum(np.nanstd(flat, axis=0), 1e-8).astype(np.float32)
        return self

    def transform(self, arr: np.ndarray) -> np.ndarray:
        return ((arr - self.mean) / self.std).astype(np.float32)

    def inverse(self, arr: np.ndarray, idx: Optional[int] = None) -> np.ndarray:
        if idx is None:
            return (arr * self.std + self.mean).astype(np.float32)
        return (arr * float(self.std[idx]) + float(self.mean[idx])).astype(np.float32)

    def to_dict(self) -> Dict[str, object]:
        return {
            "kind": "zscore",
            "mean": None if self.mean is None else self.mean.tolist(),
            "std": None if self.std is None else self.std.tolist(),
        }

    @classmethod
    def from_dict(cls, state: Dict[str, object]) -> "ZScoreScaler":
        sc = cls()
        sc.mean = None if state["mean"] is None else np.asarray(state["mean"], dtype=np.float32)
        sc.std = None if state["std"] is None else np.asarray(state["std"], dtype=np.float32)
        return sc


def scaler_from_dict(state: Dict[str, object]):
    """Reconstruct a MinMaxScaler or ZScoreScaler from a checkpoint state dict."""
    kind = state.get("kind")
    if kind == "minmax":
        return MinMaxScaler.from_dict(state)
    if kind == "zscore":
        return ZScoreScaler.from_dict(state)
    raise ValueError(f"Unknown scaler kind in checkpoint: {kind!r}")


def deseasonalize_climatology_detrend(
    arr: np.ndarray,
    train_end: Optional[int] = None,
    period: int = 12,
) -> np.ndarray:
    """Remove per-unit calendar climatology and linear trend fitted strictly on ``0:train_end``.

    Args:
        arr: Array of shape ``(N_units, T, C)``.
        train_end: Number of initial time steps used to fit climatology and trend (defaults to T).
        period: Seasonal cycle length (12 for monthly data, 365 for daily data).

    Returns:
        Deseasonalized and detrended array of shape ``(N_units, T, C)``.
    """
    n_units, T, C = arr.shape
    t_fit = T if train_end is None else int(train_end)
    out = np.array(arr, dtype=np.float32, copy=True)
    t_all = np.arange(T, dtype=np.float64)
    t_tr = np.arange(t_fit, dtype=np.float64)

    # 1. Remove per-unit calendar climatology fitted on 0..t_fit-1
    for m in range(period):
        tr_idx = np.arange(m, t_fit, period)
        all_idx = np.arange(m, T, period)
        if tr_idx.size > 0:
            clim = np.nanmean(out[:, tr_idx, :], axis=1, keepdims=True)
            out[:, all_idx, :] -= clim

    # 2. Remove per-unit linear trend fitted on 0..t_fit-1
    t_c = t_tr - t_tr.mean()
    denom = float(np.sum(t_c * t_c)) + 1e-12
    y_tr = out[:, :t_fit, :].astype(np.float64)
    y_mean = np.nanmean(y_tr, axis=1, keepdims=True)
    slope = np.nansum((y_tr - y_mean) * t_c[None, :, None], axis=1, keepdims=True) / denom
    trend = y_mean + slope * (t_all[None, :, None] - t_tr.mean())
    out = (out - trend).astype(np.float32)
    return out


def build_sliding_windows(
    core: np.ndarray,
    seq_len: int,
    aux: Optional[np.ndarray] = None,
    static: Optional[np.ndarray] = None,
    lat: Optional[np.ndarray] = None,
    lon: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Build valid sliding windows from multi-unit arrays ``(N_units, T, V)``.

    For each unit ``p`` and target timestamp ``t >= seq_len - 1``, window ``x`` spans
    ``t - seq_len + 1 .. t`` (length ``K = seq_len``) and prediction target ``y`` is
    ``core[p, t, :]``. Inside ``PredictModel``, Layer-1 diagonal shift and Q/K truncation
    guarantee that predicting channel ``j`` at step ``t`` never observes ``core[p, t, j]``.
    """
    n_units, T, V = core.shape
    xs, ys, pids, tids = [], [], [], []
    auxs = [] if aux is not None else None

    for p in range(n_units):
        for t in range(seq_len - 1, T):
            w_core = core[p, t - seq_len + 1 : t + 1]
            if not np.isfinite(w_core).all():
                continue
            if aux is not None:
                w_aux = aux[p, t - seq_len + 1 : t + 1]
                if not np.isfinite(w_aux).all():
                    continue
                auxs.append(w_aux)
            xs.append(w_core)
            ys.append(core[p, t])
            pids.append(p)
            tids.append(t)

    pid_arr = np.asarray(pids, dtype=np.int64)
    out = {
        "x": np.asarray(xs, dtype=np.float32),          # (N_win, K, V)
        "y": np.asarray(ys, dtype=np.float32),          # (N_win, V)
        "unit_id": pid_arr,
        "time_idx": np.asarray(tids, dtype=np.int64),
    }
    if auxs is not None:
        out["aux"] = np.asarray(auxs, dtype=np.float32)
    if static is not None:
        out["static"] = np.asarray(static[pid_arr], dtype=np.float32)
    if lat is not None and lon is not None:
        out["lat"] = np.asarray(lat[pid_arr], dtype=np.float32)
        out["lon"] = np.asarray(lon[pid_arr], dtype=np.float32)
    return out


@torch.no_grad()
def verify_zero_target_leakage(
    model: torch.nn.Module,
    x: torch.Tensor,
    target_idx: int = -1,
    lat: Optional[torch.Tensor] = None,
    lon: Optional[torch.Tensor] = None,
    aux: Optional[torch.Tensor] = None,
    static: Optional[torch.Tensor] = None,
) -> float:
    """Perturb target channel at the last input step and verify zero output change."""
    model.eval()
    device = next(model.parameters()).device
    xb = (x[:16, ..., None] if x.ndim == 3 else x[:16]).to(device=device, dtype=torch.float32)
    lat_b = lat[:16].to(device=device, dtype=torch.float32) if lat is not None else None
    lon_b = lon[:16].to(device=device, dtype=torch.float32) if lon is not None else None
    aux_b = (
        (aux[:16, ..., None] if aux.ndim == 3 else aux[:16]).to(device=device, dtype=torch.float32)
        if aux is not None
        else None
    )
    st_b = static[:16].to(device=device, dtype=torch.float32) if static is not None else None

    tgt = target_idx if target_idx >= 0 else xb.shape[2] + target_idx
    xb_pert = xb.clone()
    xb_pert[:, -1, tgt, 0] += 10.0

    y1 = model(xb, lat_b if model.use_geo else None, lon_b if model.use_geo else None, aux_b, st_b)[:, 0, tgt, 0]
    y2 = model(xb_pert, lat_b if model.use_geo else None, lon_b if model.use_geo else None, aux_b, st_b)[:, 0, tgt, 0]
    return float((y1 - y2).abs().max().item())

