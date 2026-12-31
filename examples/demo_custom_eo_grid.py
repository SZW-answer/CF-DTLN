#!/usr/bin/env python
"""Self-contained Multi-Site Geo-Conditioned Time-Series Demo (AttnLRP + Distributed-Lag).

Demonstrates the full multivariate workflow on a compact synthetic multi-unit monthly
dataset (24 sites x 144 steps) with known ground-truth structure:
  - Core series (V = 4): [Precipitation (P), Groundwater (GW), Runoff (R), Target (EVI)]
  - Dynamic conditions (A = 2): [Air Temperature (T2m), Root-Zone Soil Moisture (SMrz)]
  - Static attributes (S = 2): [Elevation (DEM), Water-Table Depth (WTD)]
  - Spatial coordinates: (lat, lon) in degrees (optional in general time-series tasks)
  - Prescribed mechanism:
      * Precipitation drives EVI at short lag (lag = 1 month), attenuated under warm T2m anomalies.
      * Groundwater drives EVI strongly at longer lag (lag = 4 months) in shallow-WTD sites.
      * Runoff has weaker contribution at lag = 2 months.

Outputs:
  - Zero-target-leakage verification.
  - Unified single-pass causal shares, physical strengths, distributed-lag responses,
    optimal lags, and condition modulation correlations.
  - Exact physical conservation verification (total energy & lag-sum conservation).
  - Commented-out optional Integrated Gradients (IG) secondary cross-check.

Usage:
    python examples/demo_custom_eo_grid.py --steps 300
"""

import argparse
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cfdtln import (
    MinMaxScaler,
    PredictModel,
    ZScoreScaler,
    build_optimizers,
    build_sliding_windows,
    compute_attnlrp_and_lag,
    compute_ig_crosscheck,
    compute_regression_metrics,
    deseasonalize_climatology_detrend,
    set_relprop_recording,
    verify_zero_target_leakage,
)


def make_synthetic_eo_grid(n_sites: int = 24, T: int = 144, seed: int = 42):
    """Generate a synthetic geo-conditioned monthly EO cube with known lags and modulation."""
    rng = np.random.default_rng(seed)
    t = np.arange(T, dtype=np.float64)
    season = np.sin(2.0 * np.pi * t / 12.0)

    lat = rng.uniform(37.0, 46.0, size=n_sites).astype(np.float32)
    lon = rng.uniform(78.0, 102.0, size=n_sites).astype(np.float32)
    dem = rng.uniform(500.0, 3200.0, size=n_sites).astype(np.float32)
    wtd = rng.uniform(2.0, 28.0, size=n_sites).astype(np.float32)
    static = np.stack([dem, wtd], axis=-1).astype(np.float32)

    # Dynamic environmental conditions: T2m (seasonal cycle + interannual anomaly) and SMrz
    t2m_anom = np.zeros((n_sites, T), dtype=np.float64)
    for m in range(1, T):
        t2m_anom[:, m] = 0.65 * t2m_anom[:, m - 1] + rng.normal(0.0, 1.2, size=n_sites)
    t2m_anom = (t2m_anom - t2m_anom.mean(axis=1, keepdims=True)) / (t2m_anom.std(axis=1, keepdims=True) + 1e-6)
    t2m = (10.0 + 12.0 * season[None, :] + 3.0 * t2m_anom).astype(np.float32)
    smrz = (0.20 + 0.05 * season[None, :] + rng.normal(0.0, 0.03, size=(n_sites, T))).astype(np.float32)
    aux = np.stack([t2m, smrz], axis=-1)

    # Candidate hydrological drivers: P (short-memory), GW (smooth persistent), R (moderate)
    P = np.zeros((n_sites, T), dtype=np.float64)
    GW = np.zeros((n_sites, T), dtype=np.float64)
    R = np.zeros((n_sites, T), dtype=np.float64)
    for m in range(1, T):
        P[:, m] = 0.20 * P[:, m - 1] + rng.normal(0.0, 1.0, size=n_sites)
        GW[:, m] = 0.78 * GW[:, m - 1] + rng.normal(0.0, 0.65, size=n_sites)
        R[:, m] = 0.45 * R[:, m - 1] + rng.normal(0.0, 0.8, size=n_sites)

    # Target EVI: GW dominates (lag 4), P is attenuated by warm T2m anomalies (lag 1), R weaker (lag 2)
    shallow_w = np.clip(1.3 - wtd / 25.0, 0.45, 1.25)[:, None]
    EVI = np.zeros((n_sites, T), dtype=np.float64)
    for m in range(5, T):
        thermal_gate = np.clip(1.0 - 0.50 * t2m_anom[:, m], 0.15, 1.85)
        EVI[:, m] = (
            0.35 * EVI[:, m - 1]
            + 0.55 * thermal_gate * P[:, m - 1]
            + 0.75 * shallow_w[:, 0] * GW[:, m - 4]
            + 0.18 * R[:, m - 2]
            + 0.20 * season[m]
            + rng.normal(0.0, 0.15, size=n_sites)
        )

    core = np.stack([P, GW, R, EVI], axis=-1).astype(np.float32)
    return core, aux.astype(np.float32), static, lat, lon


def main():
    parser = argparse.ArgumentParser(description="CF-DTLN Multi-Site Geo-Conditioned EO Demo.")
    parser.add_argument("--steps", type=int, default=300, help="Training iterations.")
    parser.add_argument("--device", type=str, default="auto", help="'auto', 'cpu', or 'cuda:0'.")
    args = parser.parse_args()

    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device)
    )
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    rng = np.random.default_rng(42)

    # 1. Generate and preprocess dataset (train-only climatology detrend + [0.1, 1.0] scaling)
    core, aux, static, lat, lon = make_synthetic_eo_grid(n_sites=24, T=144, seed=42)
    driver_names = ["Precipitation (true lag 1)", "Groundwater (true lag 4)", "Runoff (true lag 2)"]
    core_d = deseasonalize_climatology_detrend(core, period=12)
    aux_d = deseasonalize_climatology_detrend(aux, period=12)

    tr_units = np.arange(0, 18)
    va_units = np.arange(18, 24)
    core_sc = MinMaxScaler(0.1, 1.0).fit(core_d[tr_units])
    aux_sc = MinMaxScaler(0.1, 1.0).fit(aux_d[tr_units])
    st_sc = ZScoreScaler().fit(static[tr_units])

    seq_len = 12
    win = build_sliding_windows(
        core_sc.transform(core_d),
        seq_len=seq_len,
        aux=aux_sc.transform(aux_d),
        static=st_sc.transform(static),
        lat=lat,
        lon=lon,
    )
    tr_idx = np.where(np.isin(win["unit_id"], tr_units))[0]
    va_idx = np.where(np.isin(win["unit_id"], va_units))[0]

    # 2. Build compact geo-conditioned CF-DTLN (with GeoPE + CMF + CondGate + LagHead)
    model = PredictModel(
        series_num=4, seq_len=seq_len, d_model=64, n_head=4, n_layers=2, ffn_hidden=128,
        dropout=0.0, tau=1.0, use_geo=True, aux_num=2, static_dim=2,
        cond_gate=True, gate_hidden=32, gate_anom=True,
        lag_head=10, lag_head_anchor="zero", out_init="centered",
    ).to(device)
    zero_ref = core_sc.transform(np.zeros((1, 4), dtype=np.float32))[0, :3]
    model.lag_head.set_zero_reference(torch.as_tensor(zero_ref, dtype=torch.float32))

    # Strict zero-target-leakage assertion
    leak = verify_zero_target_leakage(
        model,
        x=torch.as_tensor(win["x"][va_idx[:16]]),
        target_idx=3,
        lat=torch.as_tensor(win["lat"][va_idx[:16]]),
        lon=torch.as_tensor(win["lon"][va_idx[:16]]),
        aux=torch.as_tensor(win["aux"][va_idx[:16]]),
        static=torch.as_tensor(win["static"][va_idx[:16]]),
    )
    assert leak == 0.0, f"Leakage detected: {leak}"

    # 3. Train with hybrid Muon + AdamW
    opts = build_optimizers(model, lr=1.5e-3, kernel_lr=1.5e-2, gate_lr=4e-3, weight_decay=0.02)
    scheds = [torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=max(1, args.steps), eta_min=1e-5) for o in opts]
    set_relprop_recording(False)
    for _ in range(args.steps):
        model.train()
        b = rng.choice(tr_idx, size=256, replace=False)
        xb = torch.as_tensor(win["x"][b, :, :, None], device=device)
        yb = torch.as_tensor(win["y"][b, None, :, None], device=device)
        lat_b = torch.as_tensor(win["lat"][b], device=device)
        lon_b = torch.as_tensor(win["lon"][b], device=device)
        aux_b = torch.as_tensor(win["aux"][b, :, :, None], device=device)
        st_b = torch.as_tensor(win["static"][b], device=device)
        loss = F.mse_loss(model(xb, lat_b, lon_b, aux_b, st_b), yb)
        for o in opts:
            o.zero_grad(set_to_none=True)
        loss.backward()
        for o in opts:
            o.step()
        for sc in scheds:
            sc.step()

    # 4. Evaluate held-out spatial units
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        pv = model(
            torch.as_tensor(win["x"][va_idx, :, :, None], device=device),
            torch.as_tensor(win["lat"][va_idx], device=device),
            torch.as_tensor(win["lon"][va_idx], device=device),
            torch.as_tensor(win["aux"][va_idx, :, :, None], device=device),
            torch.as_tensor(win["static"][va_idx], device=device),
        )[:, 0, -1, 0].cpu().numpy()
    m_reg = compute_regression_metrics(core_sc.inverse(win["y"][va_idx, -1], idx=3), core_sc.inverse(pv, idx=3))

    # 5. Unified Single-Pass Distributed-Lag Attribution
    x_va = torch.as_tensor(win["x"][va_idx])
    aux_va = torch.as_tensor(win["aux"][va_idx])
    st_va = torch.as_tensor(win["static"][va_idx])
    lat_va = torch.as_tensor(win["lat"][va_idx])
    lon_va = torch.as_tensor(win["lon"][va_idx])
    uid_va = torch.as_tensor(win["unit_id"][va_idx])

    attr = compute_attnlrp_and_lag(
        model=model,
        x=x_va,
        target_idx=3,
        lat=lat_va,
        lon=lon_va,
        aux=aux_va,
        static=st_va,
        unit_ids=uid_va,
        batch_size=128,
        min_lag=1,              # Monthly delayed memory (excludes instantaneous lag 0)
        exclude_oldest=2,
        positive_only_lag=True,
        include_ig_crosscheck=False,
    )

    # Verify exact physical conservation properties of unified lag fusion
    err_energy = float(np.max(np.abs(attr["strength"][:, :3].sum(axis=-1) - attr["strength_in"][:, :3].sum(axis=-1))))
    err_lag = float(np.max(np.abs(attr["lag_response"][:, :3, :].sum(axis=-1) - attr["strength"][:, :3])))

    print(f"\n=== CF-DTLN Multi-Site Geo-Conditioned EO Demo ({time.time() - t0:.1f}s, device={device}) ===")
    print(f"  Zero-Leakage Check : max |delta yhat| = {leak:.1e}")
    print(f"  Conservation Check : total energy err = {err_energy:.2e} | lag sum err = {err_lag:.2e}")
    print(f"  Held-Out Forecast  : R2={m_reg['R2']:.4f} | RMSE={m_reg['RMSE']:.4f} | CC={m_reg['CC']:.4f}")
    print("  Unified Single-Pass Distributed-Lag Attribution:")
    sh_fused = np.nanmean(attr["driver_share"], axis=0) * 100.0
    sh_in = np.nanmean(attr["driver_share_in"], axis=0) * 100.0
    sh_str = np.nanmean(attr["driver_share_str"], axis=0) * 100.0
    for j, nm in enumerate(driver_names):
        lags_f = attr["optimal_lag"][:, j]
        lags_in = attr["optimal_lag_in"][:, j]
        lags_lh = attr["optimal_lag_head"][:, j]
        f_med = float(np.nanmedian(lags_f[lags_f >= 0])) if np.any(lags_f >= 0) else -1.0
        in_med = float(np.nanmedian(lags_in[lags_in >= 0])) if np.any(lags_in >= 0) else -1.0
        lh_med = float(np.nanmedian(lags_lh[lags_lh >= 0])) if np.any(lags_lh >= 0) else -1.0
        mod_t2m = float(np.nanmedian(attr["modulation_r"][:, j, 0]))
        print(
            f"    {nm:28s} | Share={sh_fused[j]:5.1f}% (In {sh_in[j]:4.1f}% / Str {sh_str[j]:4.1f}%) | "
            f"Lag={f_med:3.1f} mo (In {in_med:3.1f} / LH {lh_med:3.1f}) | Mod(T2m) r={mod_t2m:+.2f}"
        )

    # -------------------------------------------------------------------------
    # Optional Secondary Cross-Check: Integrated Gradients (IG; Sundararajan et al., 2017)
    # Note: The unified single-pass AttnLRP formulation above is the primary method in the paper.
    # Uncomment the block below if you wish to compare AttnLRP shares against IG:
    #
    # ig = compute_ig_crosscheck(
    #     model=model, x=x_va, target_idx=3, lat=lat_va, lon=lon_va,
    #     aux=aux_va, static=st_va, unit_ids=uid_va, steps=8, batch_size=128,
    # )
    # ig_shares = np.nanmean(ig["driver_share_ig"], axis=0) * 100.0
    # print(f"  [Optional IG Cross-Check] Driver Shares (%): {np.round(ig_shares[:3], 1)}")
    # -------------------------------------------------------------------------


if __name__ == "__main__":
    main()
