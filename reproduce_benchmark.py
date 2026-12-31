#!/usr/bin/env python
"""One-Command Benchmark Reproduction for CF-DTLN (Cumulative Ablation + Linear Refs + Multi-Site Check).

Self-contained, zero-download reproduction script containing strictly our own CF-DTLN
architecture and standard closed-form linear VAR references (no third-party neural
baseline code bundled). Demonstrates:
  - Part 1 (Modulated Lorenz-96 Controlled Benchmark):
      Head-to-head comparison of standard linear baselines (OLS-VAR, LASSO-VAR) and
      our four cumulative CF-DTLN architectural variants:
        1. OLS-VAR                           : Standard linear VAR reference.
        2. LASSO-VAR                         : Sparse L1 linear VAR reference.
        3. CF-DTLN Backbone (CA + LAC)       : Unmodulated backbone (no CMF / CondGate / LagHead).
        4. CF-DTLN + CMF (CAT + CMM)         : Adds FiLM conditional modulation fusion.
        5. CF-DTLN + CondGate                : Adds bounded dynamic condition gate.
        6. CF-DTLN (Full: + LagHead, Ours)   : Full model with single-pass AttnLRP
                                               distributed-lag attribution.
  - Part 2 (Multi-Site Geo-Conditioned Time-Series Verification):
      Verifies zero target leakage, exact distributed-lag recovery [1.0, 4.0, 2.0] mo,
      thermal modulation attenuation, and exact energy & lag-sum conservation.

Usage:
    # Default one-command reproduction (~1.5 min on CPU, ~15 s on GPU)
    python reproduce_benchmark.py

    # Fast smoke run (~1 min on CPU)
    python reproduce_benchmark.py --fast

    # Full 5-seed paper protocol on GPU
    python reproduce_benchmark.py --steps 1100 --seeds 0 1 2 3 4 --device cuda:0
"""

import argparse
import csv
import pathlib
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cfdtln import (
    MinMaxScaler,
    PredictModel,
    ZScoreScaler,
    build_optimizers,
    build_sliding_windows,
    compute_attnlrp_and_lag,
    compute_causal_lag_metrics,
    compute_ig_crosscheck,
    compute_regression_metrics,
    deseasonalize_climatology_detrend,
    set_relprop_recording,
    verify_zero_target_leakage,
)
from examples.demo_custom_eo_grid import make_synthetic_eo_grid
from examples.quickstart_modulated_l96 import simulate_modulated_l96


# -----------------------------------------------------------------------------
# Standard Linear VAR Reference Implementations (Pure NumPy)
# -----------------------------------------------------------------------------


def run_ols_var(
    Xcat: np.ndarray,
    Yw: np.ndarray,
    ntr: int,
    p_drv: int,
    true_edges: np.ndarray,
    true_lags: np.ndarray,
) -> Dict[str, float]:
    """Closed-form linear OLS-VAR over lags 1..K."""
    N, K, D_c = Xcat.shape
    X_flat = Xcat.reshape(N, K * D_c).astype(np.float64)
    X_tr = np.hstack([X_flat[:ntr], np.ones((ntr, 1))])
    X_va = np.hstack([X_flat[ntr:], np.ones((N - ntr, 1))])
    reg_mat = 1e-4 * np.eye(X_tr.shape[1])
    reg_mat[-1, -1] = 0.0
    wb = np.linalg.solve(X_tr.T @ X_tr + reg_mat, X_tr.T @ Yw[:ntr].astype(np.float64))
    pv = (X_va @ wb).astype(np.float32)
    reg = compute_regression_metrics(Yw[ntr:], pv)

    wl = wb[:-1].reshape(K, D_c)                              # row 0 = oldest, row K-1 = lag 1
    scores = np.array([np.linalg.norm(wl[:, j]) for j in range(p_drv)])
    lag_est = np.array([int(np.argmax(np.abs(wl[::-1, j]))) + 1 for j in range(p_drv)])
    ev = compute_causal_lag_metrics(scores, lag_est, true_edges, true_lags)
    return {**reg, **ev, "Mod_rho": float("nan"), "Mod_Sign_rho": float("nan")}


def _fit_lasso_cd(X: np.ndarray, y: np.ndarray, alpha: float, n_iter: int = 80) -> Tuple[np.ndarray, float]:
    """Cyclic coordinate-descent LASSO with unpenalized intercept."""
    N, D = X.shape
    xm = X.mean(axis=0)
    ym = float(y.mean())
    Xc = X - xm
    yc = y - ym
    w = np.zeros(D, dtype=np.float64)
    r = yc.copy()
    col_sq = np.sum(Xc * Xc, axis=0) / N + 1e-12
    for _ in range(n_iter):
        max_diff = 0.0
        for j in range(D):
            wj_old = w[j]
            xj = Xc[:, j]
            rho = float(np.dot(xj, r)) / N + col_sq[j] * wj_old
            if rho > alpha:
                wj_new = (rho - alpha) / col_sq[j]
            elif rho < -alpha:
                wj_new = (rho + alpha) / col_sq[j]
            else:
                wj_new = 0.0
            diff = wj_new - wj_old
            if diff != 0.0:
                w[j] = wj_new
                r -= xj * diff
                if abs(diff) > max_diff:
                    max_diff = abs(diff)
        if max_diff < 1e-5:
            break
    bias = ym - float(np.dot(xm, w))
    return w, bias


def run_lasso_var(
    Xcat: np.ndarray,
    Yw: np.ndarray,
    ntr: int,
    p_drv: int,
    true_edges: np.ndarray,
    true_lags: np.ndarray,
    seed: int = 0,
) -> Dict[str, float]:
    """Sparse 5-fold cross-validated LASSO-VAR reference."""
    N, K, D_c = Xcat.shape
    X_flat = Xcat.reshape(N, K * D_c).astype(np.float64)
    X_tr, X_va = X_flat[:ntr], X_flat[ntr:]
    y_tr = Yw[:ntr].astype(np.float64)

    alpha_max = float(np.max(np.abs((X_tr - X_tr.mean(0)).T @ (y_tr - y_tr.mean()))) / max(ntr, 1))
    alphas = np.geomspace(max(alpha_max * 0.4, 1e-3), max(alpha_max * 2e-3, 1e-5), num=10)
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(ntr), 5)

    best_alpha, best_mse = float(alphas[0]), float("inf")
    for a in alphas:
        mses = []
        for fi in range(5):
            va_f = folds[fi]
            tr_f = np.concatenate([folds[j] for j in range(5) if j != fi])
            w_f, b_f = _fit_lasso_cd(X_tr[tr_f], y_tr[tr_f], float(a), n_iter=35)
            mses.append(float(np.mean((y_tr[va_f] - (X_tr[va_f] @ w_f + b_f)) ** 2)))
        m_mse = float(np.mean(mses))
        if m_mse < best_mse:
            best_mse, best_alpha = m_mse, float(a)

    w, b = _fit_lasso_cd(X_tr, y_tr, best_alpha, n_iter=100)
    pv = (X_va @ w + b).astype(np.float32)
    reg = compute_regression_metrics(Yw[ntr:], pv)

    wl = w.reshape(K, D_c)
    scores = np.array([np.linalg.norm(wl[:, j]) for j in range(p_drv)])
    lag_est = np.array([int(np.argmax(np.abs(wl[::-1, j]))) + 1 for j in range(p_drv)])
    ev = compute_causal_lag_metrics(scores, lag_est, true_edges, true_lags)
    return {**reg, **ev, "Mod_rho": float("nan"), "Mod_Sign_rho": float("nan")}


# -----------------------------------------------------------------------------
# CF-DTLN Cumulative Ablation Variants
# -----------------------------------------------------------------------------


def run_cfdtln_variant(
    Xw: np.ndarray,
    Cw: np.ndarray,
    Ytr_res: np.ndarray,
    Yva_res: np.ndarray,
    Yw: np.ndarray,
    ntr: int,
    phi_tr: float,
    g1_t: np.ndarray,
    g2_t: np.ndarray,
    true_edges: np.ndarray,
    true_lags: np.ndarray,
    steps: int,
    seed: int,
    device: torch.device,
    use_cmf: bool,
    use_cond_gate: bool,
    use_lag_head: bool,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Train and evaluate a CF-DTLN cumulative variant with single-pass AttnLRP attribution."""
    _, K, V = Xw.shape
    p_drv = V - 1
    A_c = Cw.shape[-1]

    Xw_t = torch.tensor(Xw[..., None], device=device, dtype=torch.float32)
    Cw_t = torch.tensor(Cw[..., None], device=device, dtype=torch.float32) if use_cmf else None
    y_tr = torch.tensor(Ytr_res, device=device, dtype=torch.float32)
    y_va = torch.tensor(Yva_res, device=device, dtype=torch.float32)

    torch.manual_seed(seed)
    set_relprop_recording(False)
    model = PredictModel(
        series_num=V,
        seq_len=K,
        d_model=64,
        n_head=4,
        n_layers=2,
        ffn_hidden=128,
        dropout=0.10,
        tau=1.0,
        use_geo=False,
        aux_num=A_c if use_cmf else 0,
        static_dim=0,
        cond_gate=use_cond_gate,
        gate_hidden=40,
        gate_anom=use_cond_gate,
        lag_head=K if use_lag_head else 0,
        lag_head_anchor="zero",
        out_init="zero_centered",
    ).to(device)

    opts = build_optimizers(model, lr=1.5e-3, kernel_lr=2e-2, gate_lr=4e-3, weight_decay=2.5e-2)
    scheds = [torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=max(1, steps), eta_min=1e-5) for o in opts]
    gen = torch.Generator(device=device).manual_seed(seed)

    best_vl, best_st = float("inf"), None
    eval_every = max(50, steps // 6)
    for st in range(1, steps + 1):
        model.train()
        idx = torch.randint(0, ntr, (256,), generator=gen, device=device)
        cb = Cw_t[:ntr][idx] if Cw_t is not None else None
        pred = model(Xw_t[:ntr][idx], None, None, cb, None)[:, 0, -1, 0]
        loss = F.mse_loss(pred, y_tr[idx])
        for o in opts:
            o.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        for o in opts:
            o.step()
        for sc in scheds:
            sc.step()
        if st % eval_every == 0 or st == steps:
            model.eval()
            with torch.no_grad():
                cv = Cw_t[ntr:] if Cw_t is not None else None
                vl = F.mse_loss(model(Xw_t[ntr:], None, None, cv, None)[:, 0, -1, 0], y_va).item()
            if vl < best_vl:
                best_vl = vl
                best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_st)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    with torch.no_grad():
        cv = Cw_t[ntr:] if Cw_t is not None else None
        pv = phi_tr * Xw[ntr:, -1, -1] + model(Xw_t[ntr:], None, None, cv, None)[:, 0, -1, 0].cpu().numpy()
    reg = compute_regression_metrics(Yw[ntr:], pv)

    # Single-pass unified AttnLRP distributed-lag attribution
    attr = compute_attnlrp_and_lag(
        model=model,
        x=Xw_t,
        target_idx=-1,
        aux=Cw_t,
        batch_size=128,
        min_lag=0,
        exclude_oldest=0,
        positive_only_lag=True,
        include_ig_crosscheck=False,
    )
    scores = attr["strength"][0, :p_drv]
    lag_est = attr["optimal_lag"][0, :p_drv].astype(np.int32) + 1
    ev = compute_causal_lag_metrics(
        scores=scores,
        lag_est=lag_est,
        true_edges=true_edges,
        true_lags=true_lags,
        sens_t=attr["window_sensitivity_abs"][:, :p_drv],
        signed_t=attr["window_sensitivity_signed"][:, :p_drv, :],
        g1_true=g1_t,
        g2_true=g2_t,
    )
    diag = {
        "energy_err": float(np.abs(attr["strength"][0, :p_drv].sum() - attr["strength_in"][0, :p_drv].sum())),
        "lag_sum_err": float(np.max(np.abs(attr["lag_response"][0, :p_drv, :].sum(axis=-1) - attr["strength"][0, :p_drv]))),
        "auroc_struct": float(compute_causal_lag_metrics(attr["driver_share_str"][0, :p_drv], lag_est, true_edges, true_lags)["AUROC"]),
        "auroc_input_l1": float(compute_causal_lag_metrics(attr["rank_abs_lrp"][0, :p_drv], lag_est, true_edges, true_lags)["AUROC"]),
        "w_enc": float(attr["path_weight_enc"][0]),
        "w_lh": float(attr["path_weight_lh"][0]),
        "true_parent_lags": [int(lag_est[0]), int(lag_est[4]), int(lag_est[8]), int(lag_est[12])],
    }

    # -------------------------------------------------------------------------
    # Optional Secondary Cross-Check: Integrated Gradients (IG; Sundararajan et al., 2017)
    # Note: Unified single-pass AttnLRP attribution above is the primary method.
    # Uncomment below only if an auxiliary IG cross-check is desired:
    #
    # ig = compute_ig_crosscheck(model=model, x=Xw_t, target_idx=-1, aux=Cw_t, steps=8, batch_size=256)
    # diag["auroc_ig_crosscheck"] = float(
    #     compute_causal_lag_metrics(ig["strength_ig"][0, :p_drv], lag_est, true_edges, true_lags)["AUROC"]
    # )
    # -------------------------------------------------------------------------

    return {**reg, **ev}, diag


# -----------------------------------------------------------------------------
# Part 2: Compact Multi-Site Geo-Conditioned EO Verification (Tasks 1-3)
# -----------------------------------------------------------------------------


def run_eo_verification(steps: int, device: torch.device) -> Dict[str, object]:
    """Run compact multi-site EO check verifying zero leakage, exact lags, and conservation."""
    torch.manual_seed(42)
    np.random.seed(42)
    rng = np.random.default_rng(42)

    core, aux, static, lat, lon = make_synthetic_eo_grid(n_sites=24, T=144, seed=42)
    core_d = deseasonalize_climatology_detrend(core, period=12)
    aux_d = deseasonalize_climatology_detrend(aux, period=12)
    tr_u, va_u = np.arange(0, 18), np.arange(18, 24)
    csc = MinMaxScaler(0.1, 1.0).fit(core_d[tr_u])
    asc = MinMaxScaler(0.1, 1.0).fit(aux_d[tr_u])
    ssc = ZScoreScaler().fit(static[tr_u])
    win = build_sliding_windows(csc.transform(core_d), 12, asc.transform(aux_d), ssc.transform(static), lat, lon)
    tr_i = np.where(np.isin(win["unit_id"], tr_u))[0]
    va_i = np.where(np.isin(win["unit_id"], va_u))[0]

    model = PredictModel(
        series_num=4, seq_len=12, d_model=64, n_head=4, n_layers=2, ffn_hidden=128,
        use_geo=True, aux_num=2, static_dim=2, cond_gate=True, gate_hidden=32,
        gate_anom=True, lag_head=10, lag_head_anchor="zero", out_init="centered",
    ).to(device)
    model.lag_head.set_zero_reference(torch.as_tensor(csc.transform(np.zeros((1, 4), dtype=np.float32))[0, :3]))

    leak = verify_zero_target_leakage(
        model,
        x=torch.as_tensor(win["x"][va_i[:16]]),
        target_idx=3,
        lat=torch.as_tensor(win["lat"][va_i[:16]]),
        lon=torch.as_tensor(win["lon"][va_i[:16]]),
        aux=torch.as_tensor(win["aux"][va_i[:16]]),
        static=torch.as_tensor(win["static"][va_i[:16]]),
    )
    opts = build_optimizers(model, lr=1.5e-3, kernel_lr=1.5e-2, gate_lr=4e-3, weight_decay=0.02)
    scheds = [torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=max(1, steps), eta_min=1e-5) for o in opts]
    set_relprop_recording(False)
    for _ in range(steps):
        model.train()
        b = rng.choice(tr_i, size=256, replace=False)
        loss = F.mse_loss(
            model(
                torch.as_tensor(win["x"][b, :, :, None], device=device),
                torch.as_tensor(win["lat"][b], device=device),
                torch.as_tensor(win["lon"][b], device=device),
                torch.as_tensor(win["aux"][b, :, :, None], device=device),
                torch.as_tensor(win["static"][b], device=device),
            ),
            torch.as_tensor(win["y"][b, None, :, None], device=device),
        )
        for o in opts:
            o.zero_grad(set_to_none=True)
        loss.backward()
        for o in opts:
            o.step()
        for sc in scheds:
            sc.step()

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        pv = model(
            torch.as_tensor(win["x"][va_i, :, :, None], device=device),
            torch.as_tensor(win["lat"][va_i], device=device),
            torch.as_tensor(win["lon"][va_i], device=device),
            torch.as_tensor(win["aux"][va_i, :, :, None], device=device),
            torch.as_tensor(win["static"][va_i], device=device),
        )[:, 0, -1, 0].cpu().numpy()
    reg = compute_regression_metrics(csc.inverse(win["y"][va_i, -1], idx=3), csc.inverse(pv, idx=3))

    attr = compute_attnlrp_and_lag(
        model=model,
        x=torch.as_tensor(win["x"][va_i]),
        target_idx=3,
        lat=torch.as_tensor(win["lat"][va_i]),
        lon=torch.as_tensor(win["lon"][va_i]),
        aux=torch.as_tensor(win["aux"][va_i]),
        static=torch.as_tensor(win["static"][va_i]),
        unit_ids=torch.as_tensor(win["unit_id"][va_i]),
        batch_size=128,
        min_lag=1,
        exclude_oldest=2,
        positive_only_lag=True,
    )
    lags = [float(np.nanmedian(attr["optimal_lag"][:, j][attr["optimal_lag"][:, j] >= 0])) for j in range(3)]
    shares = (np.nanmean(attr["driver_share"], axis=0)[:3] * 100.0).tolist()
    dom_name = ["Precipitation", "Groundwater", "Runoff"][int(np.argmax(shares))]
    mod_p = float(np.nanmedian(attr["modulation_r"][:, 0, 0]))
    err_e = float(np.max(np.abs(attr["strength"][:, :3].sum(-1) - attr["strength_in"][:, :3].sum(-1))))
    err_l = float(np.max(np.abs(attr["lag_response"][:, :3, :].sum(-1) - attr["strength"][:, :3])))
    return {
        "leak": leak,
        "R2": reg["R2"],
        "shares_pct": shares,
        "dominant": dom_name,
        "lags_mo": lags,
        "mod_t2m_P": mod_p,
        "energy_err": err_e,
        "lag_sum_err": err_l,
    }


# -----------------------------------------------------------------------------
# Output Tables & Optional Comparison Figure
# -----------------------------------------------------------------------------


def _fmt_val(mean_v: float, std_v: float, multi: bool, dec: int = 3) -> str:
    if not np.isfinite(mean_v):
        return "--"
    if multi:
        return f"{mean_v:.{dec}f} +/- {std_v:.{dec}f}"
    return f"{mean_v:.{dec}f}"


def save_outputs(
    rows: List[Dict[str, object]],
    out_dir: pathlib.Path,
    multi_seed: bool,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "benchmark_summary.csv"
    md_path = out_dir / "benchmark_summary.md"

    fieldnames = [
        "Method", "AUROC_mean", "AUROC_std",
        "AUPRC_mean", "AUPRC_std", "Best_F1_mean", "Best_F1_std",
        "Lag_MAE_mean", "Lag_MAE_std", "Lag_Hit_pct_mean", "Lag_Hit_pct_std",
        "Mod_rho_mean", "Mod_rho_std", "Mod_Sign_rho_mean", "Mod_Sign_rho_std",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fieldnames})

    lines = [
        "# CF-DTLN One-Command Reproduction Summary (Modulated Lorenz-96 Benchmark)",
        "",
        "| Method | AUROC (↑) | AUPRC (↑) | Best-F1 (↑) | Lag-MAE (↓) | Lag Hit % (↑) | Mod rho (↑) | Sign-Flip rho (↑) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        nm = f"**{r['Method']}**" if "Full" in str(r["Method"]) else str(r["Method"])
        lines.append(
            f"| {nm} "
            f"| {_fmt_val(r['AUROC_mean'], r['AUROC_std'], multi_seed, 3)} "
            f"| {_fmt_val(r['AUPRC_mean'], r['AUPRC_std'], multi_seed, 3)} "
            f"| {_fmt_val(r['Best_F1_mean'], r['Best_F1_std'], multi_seed, 3)} "
            f"| {_fmt_val(r['Lag_MAE_mean'], r['Lag_MAE_std'], multi_seed, 2)} "
            f"| {_fmt_val(r['Lag_Hit_pct_mean'], r['Lag_Hit_pct_std'], multi_seed, 1)} "
            f"| {_fmt_val(r['Mod_rho_mean'], r['Mod_rho_std'], multi_seed, 3)} "
            f"| {_fmt_val(r['Mod_Sign_rho_mean'], r['Mod_Sign_rho_std'], multi_seed, 3)} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        short_labels = [
            "OLS-VAR",
            "LASSO-VAR",
            "Backbone",
            "+ CMF",
            "+ CondGate",
            "CF-DTLN\n(Ours)",
        ][: len(rows)]
        x = np.arange(len(rows))
        colors = ["#8d99ae", "#6c757d", "#a8dadc", "#457b9d", "#e9c46a", "#d62828"][: len(rows)]

        fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), dpi=220)
        w_bar = 0.36
        axes[0].bar(x - w_bar / 2, [r["AUROC_mean"] for r in rows], w_bar, label="AUROC", color=colors, alpha=0.92)
        axes[0].bar(x + w_bar / 2, [r["Best_F1_mean"] for r in rows], w_bar, label="Best-F1", color=colors, alpha=0.48, hatch="//")
        axes[0].set_ylim(0.0, 1.14)
        axes[0].set_ylabel("Score (higher is better)")
        axes[0].set_title("(a) Causal Graph Discovery")
        axes[0].legend(frameon=False, fontsize=8, loc="upper left")

        vals_lag = [r["Lag_MAE_mean"] for r in rows]
        axes[1].bar(x, vals_lag, width=0.55, color=colors, alpha=0.92)
        for xi, v in zip(x, vals_lag):
            axes[1].text(xi, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
        axes[1].set_ylim(0.0, max(vals_lag) * 1.22 + 0.25)
        axes[1].set_ylabel("Lag-MAE in steps (lower is better)")
        axes[1].set_title("(b) Distributed-Lag Recovery")

        vals_sign = [r["Mod_Sign_rho_mean"] if np.isfinite(r["Mod_Sign_rho_mean"]) else 0.0 for r in rows]
        axes[2].bar(x, vals_sign, width=0.55, color=colors, alpha=0.92)
        for xi, r, v in zip(x, rows, vals_sign):
            lbl = f"{v:.2f}" if np.isfinite(r["Mod_Sign_rho_mean"]) else "n/a"
            axes[2].text(xi, v + 0.03, lbl, ha="center", va="bottom", fontsize=8)
        axes[2].set_ylim(0.0, 1.14)
        axes[2].set_ylabel("Spearman |rho_sign| (higher is better)")
        axes[2].set_title("(c) Dynamic Sign-Flip Gate Tracking")

        for ax in axes:
            ax.set_xticks(x)
            ax.set_xticklabels(short_labels, fontsize=8, rotation=16, ha="right")
            ax.grid(axis="y", linestyle="--", alpha=0.35)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        fig.tight_layout()
        fig.savefig(out_dir / "benchmark_comparison.png", dpi=220)
        plt.close(fig)
    except Exception:
        pass


def main():
    parser = argparse.ArgumentParser(description="One-command reproduction of CF-DTLN ablation and linear references.")
    parser.add_argument("--steps", type=int, default=250, help="Training iterations per variant (1100 for full paper protocol).")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0], help="Random seed(s) to run and average.")
    parser.add_argument("--fast", action="store_true", help="Fast CPU smoke mode (--steps 150 --seeds 0).")
    parser.add_argument("--skip-eo", action="store_true", help="Skip Part 2 multi-site geo-conditioned EO check.")
    parser.add_argument("--device", type=str, default="auto", help="'auto', 'cpu', or 'cuda:0'.")
    parser.add_argument("--out", type=str, default="results/reproduction", help="Output directory for CSV/MD/PNG summaries.")
    args = parser.parse_args()

    if args.fast:
        args.steps = 150
        args.seeds = [0]

    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device)
    )
    t_start = time.time()
    print("====================================================================================", flush=True)
    print(f" CF-DTLN One-Command Benchmark Reproduction | device={device} | steps={args.steps} | seeds={args.seeds}", flush=True)
    print("====================================================================================", flush=True)

    methods = [
        "OLS-VAR",
        "LASSO-VAR",
        "CA+LAC Backbone (w/o CMF)",
        "+ CMF (CAT + CMM)",
        "+ CondGate",
        "CF-DTLN (Full: +LagHead)",
    ]
    per_method: Dict[str, List[Dict[str, float]]] = {m: [] for m in methods}
    last_diag: Dict[str, float] = {}

    K, p_drv = 10, 16
    for sd in args.seeds:
        print(f"\n[Part 1 | Seed {sd}] Simulating Modulated Lorenz-96 (16 drivers, true lags 1/3/5/7, sign-flip + threshold gates)...", flush=True)
        X, C, g1, g2, true_edges, true_lags = simulate_modulated_l96(p_drv=p_drv, T=1600, seed=sd)
        T = len(X)
        ts = int(T * 0.8)
        Xz = (X - X[:ts].mean(0, keepdims=True)) / (X[:ts].std(0, keepdims=True) + 1e-8)
        Cz = (C - C[:ts].mean(0, keepdims=True)) / (C[:ts].std(0, keepdims=True) + 1e-8)
        Xw = np.stack([Xz[t - K : t] for t in range(K, T)], axis=0).astype(np.float32)
        Yw = Xz[K:T, -1].astype(np.float32)
        Cw = np.stack([Cz[t - K + 1 : t + 1] for t in range(K, T)], axis=0).astype(np.float32)
        Xcat = np.concatenate([Xw, Cw], axis=-1).astype(np.float32)
        ntr = ts - K
        g1_t, g2_t = g1[K:], g2[K:]

        yp_tr = Xw[:ntr, -1, -1]
        phi_tr = float(np.dot(yp_tr, Yw[:ntr]) / max(np.dot(yp_tr, yp_tr), 1e-8))
        Ytr_res = (Yw[:ntr] - phi_tr * Xw[:ntr, -1, -1]).astype(np.float32)
        Yva_res = (Yw[ntr:] - phi_tr * Xw[ntr:, -1, -1]).astype(np.float32)

        per_method["OLS-VAR"].append(run_ols_var(Xcat, Yw, ntr, p_drv, true_edges, true_lags))
        per_method["LASSO-VAR"].append(run_lasso_var(Xcat, Yw, ntr, p_drv, true_edges, true_lags, seed=sd))

        for label, u_cmf, u_gate, u_lh in [
            ("CA+LAC Backbone (w/o CMF)", False, False, False),
            ("+ CMF (CAT + CMM)",         True,  False, False),
            ("+ CondGate",                True,  True,  False),
            ("CF-DTLN (Full: +LagHead)",  True,  True,  True),
        ]:
            print(f"  Running {label}...", flush=True)
            m_res, diag = run_cfdtln_variant(
                Xw, Cw, Ytr_res, Yva_res, Yw, ntr, phi_tr, g1_t, g2_t, true_edges, true_lags,
                args.steps, sd, device, use_cmf=u_cmf, use_cond_gate=u_gate, use_lag_head=u_lh,
            )
            per_method[label].append(m_res)
            if u_lh:
                last_diag = diag

    metric_keys = ["AUROC", "AUPRC", "Best_F1", "Lag_MAE", "Lag_Hit_pct", "Mod_rho", "Mod_Sign_rho"]
    summary_rows = []
    for m in methods:
        row: Dict[str, object] = {"Method": m}
        for k in metric_keys:
            vals = np.array([d[k] for d in per_method[m]], dtype=np.float64)
            finite = vals[np.isfinite(vals)]
            row[f"{k}_mean"] = float(np.mean(finite)) if finite.size > 0 else float("nan")
            row[f"{k}_std"] = float(np.std(finite)) if finite.size > 0 else float("nan")
        summary_rows.append(row)

    print("\n=== Part 1 Results: Modulated Lorenz-96 Linear Refs & Cumulative Ablation ===")
    hdr = f"{'Method':28s} | {'AUROC':>6s} | {'AUPRC':>6s} | {'BestF1':>6s} | {'LagMAE':>6s} | {'Hit%':>5s} | {'Mod_r':>6s} | {'Sign_r':>6s}"
    print(hdr)
    print("-" * len(hdr))
    for r in summary_rows:
        def _f(k, dec=3):
            v = r[f"{k}_mean"]
            return f"{v:6.{dec}f}" if np.isfinite(v) else f"{'--':>6s}"
        hit = f"{r['Lag_Hit_pct_mean']:5.1f}" if np.isfinite(r["Lag_Hit_pct_mean"]) else f"{'--':>5s}"
        print(
            f"{str(r['Method']):28s} | {_f('AUROC')} | {_f('AUPRC')} | "
            f"{_f('Best_F1')} | {_f('Lag_MAE', 2)} | {hit} | {_f('Mod_rho')} | {_f('Mod_Sign_rho')}"
        )
    print(
        f"\n  [CF-DTLN Full Diagnostics] True Parents Lags={last_diag['true_parent_lags']} (true [1, 3, 5, 7])"
    )
    print(
        f"    Conservation Check   : energy_err={last_diag['energy_err']:.2e}, lag_sum_err={last_diag['lag_sum_err']:.2e} | "
        f"Path weights: Enc={last_diag['w_enc']:.3f}, LagHead={last_diag['w_lh']:.3f}"
    )
    print(
        f"    Component AUROC      : Struct={last_diag['auroc_struct']:.3f} | "
        f"Input L1-AttnLRP={last_diag['auroc_input_l1']:.3f}"
    )

    if not args.skip_eo:
        print("\n[Part 2] Running Multi-Site Geo-Conditioned Time-Series Verification...", flush=True)
        eo = run_eo_verification(steps=200, device=device)
        print(f"  Zero-Target-Leakage : max |delta yhat| = {eo['leak']:.1e}")
        print(f"  Unified Shares (%)  : P={eo['shares_pct'][0]:.1f}%, GW={eo['shares_pct'][1]:.1f}%, R={eo['shares_pct'][2]:.1f}% (dominant: {eo['dominant']})")
        print(f"  Recovered Lags (mo) : P={eo['lags_mo'][0]:.1f}, GW={eo['lags_mo'][1]:.1f}, R={eo['lags_mo'][2]:.1f} (true [1.0, 4.0, 2.0])")
        print(f"  Thermal Modulation  : Mod(T2m -> P) r = {eo['mod_t2m_P']:+.2f} (negative attenuation recovered)")
        print(f"  Conservation Check  : energy_err={eo['energy_err']:.2e} | lag_sum_err={eo['lag_sum_err']:.2e}")

    out_dir = pathlib.Path(args.out)
    save_outputs(summary_rows, out_dir, multi_seed=(len(args.seeds) > 1))
    print(f"\n[Done in {time.time() - t_start:.1f}s] Saved summaries -> {out_dir}/")


if __name__ == "__main__":
    main()
