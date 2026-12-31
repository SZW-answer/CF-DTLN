#!/usr/bin/env python
"""Self-contained Quickstart: Condition-Modulated Chaotic Lorenz-96 Benchmark.

Demonstrates non-spatial condition-modulated causal discovery and distributed-lag recovery:
  - 16 chaotic Lorenz-96 candidate drivers [x_0..x_15] + 1 target y (17 core channels).
  - 4 external dynamic conditions [c_1..c_4] (2 active regime gates + 2 nuisance conditions):
      * Sign-reversing gate g_1(t) = 1.15 * tanh(2.4 * c_1(t)) modulating true parents
        x_0 (lag 1) and x_4 (lag 3) — polarity flips between positive and negative regimes.
      * Threshold gate g_2(t) = 1.30 * sigmoid(3.2 * (c_2(t) - 0.15)) modulating true
        parents x_8 (lag 5) and x_12 (lag 7).
  - Trains CF-DTLN (CA + LAC + CMF + CondGate + LagHead) using hybrid Muon + AdamW.
  - Runs primary AttnLRP driver discovery + distributed-lag recovery + sign-flip tracking.
  - Includes a commented-out optional Integrated Gradients (IG) secondary cross-check.

Usage:
    python examples/quickstart_modulated_l96.py --steps 1100 --seed 0
    python examples/quickstart_modulated_l96.py --steps 200 --device cpu   # fast smoke test
"""

import argparse
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cfdtln import (
    PredictModel,
    build_optimizers,
    compute_attnlrp_and_lag,
    compute_causal_lag_metrics,
    compute_ig_crosscheck,
    compute_regression_metrics,
    set_relprop_recording,
)


def simulate_modulated_l96(
    p_drv: int = 16,
    T: int = 1600,
    F_force: float = 10.0,
    dt: float = 0.08,
    noise: float = 0.85,
    obs_noise: float = 0.35,
    seed: int = 0,
):
    """Integrate the 16-variable Lorenz-96 driver field and condition-modulated target y."""
    rng = np.random.default_rng(seed)
    burn = 300
    tot = T + burn
    x = rng.normal(0.0, 0.5, size=(p_drv,)) + F_force / 2.0
    xs = np.zeros((tot, p_drv), dtype=np.float64)

    def l96_rhs(s):
        return (np.roll(s, -1) - np.roll(s, 2)) * np.roll(s, 1) - s + F_force

    sub = 5
    h = dt / sub
    for t in range(tot):
        for _ in range(sub):
            k1 = l96_rhs(x)
            k2 = l96_rhs(x + 0.5 * h * k1)
            k3 = l96_rhs(x + 0.5 * h * k2)
            k4 = l96_rhs(x + h * k3)
            x = x + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        xs[t] = x
    X_drv = xs[burn:]
    X_drv = (X_drv - X_drv.mean(0, keepdims=True)) / (X_drv.std(0, keepdims=True) + 1e-8)

    # 4 external dynamic conditions: c1 (sign-flip), c2 (threshold), c3 & c4 (nuisance AR(1))
    t_ax = np.arange(T, dtype=np.float64)
    c1 = np.sin(2.0 * np.pi * t_ax / 180.0 + rng.uniform(0, 2 * np.pi)) + 0.35 * rng.normal(size=T)
    c2 = np.cos(2.0 * np.pi * t_ax / 240.0 + rng.uniform(0, 2 * np.pi)) + 0.35 * rng.normal(size=T)
    c3 = np.zeros(T)
    c4 = np.zeros(T)
    for t in range(1, T):
        c3[t] = 0.85 * c3[t - 1] + 0.5 * rng.normal()
        c4[t] = 0.85 * c4[t - 1] + 0.5 * rng.normal()
    C = np.stack([c1, c2, c3, c4], axis=-1)
    C = (C - C.mean(0, keepdims=True)) / (C.std(0, keepdims=True) + 1e-8)

    g1 = 1.15 * np.tanh(2.4 * C[:, 0])                          # Sign-reversing gate in (-1.15, +1.15)
    g2 = 1.30 / (1.0 + np.exp(-3.2 * (C[:, 1] - 0.15)))         # Threshold gate in (0, 1.30)

    # Target y driven by 4 true parents at heterogeneous lags (1, 3, 5, 7)
    y = np.zeros(T, dtype=np.float64)
    for t in range(8, T):
        forcing = (
            g1[t] * (1.20 * X_drv[t - 1, 0] + 0.95 * X_drv[t - 3, 4])
            + g2[t] * (1.10 * X_drv[t - 5, 8] + 0.95 * X_drv[t - 7, 12])
        )
        y[t] = 0.65 * y[t - 1] + forcing + noise * rng.normal()

    X_obs = np.concatenate([X_drv, y[:, None]], axis=-1) + obs_noise * rng.normal(size=(T, p_drv + 1))
    true_edges = np.zeros(p_drv, dtype=np.int32)
    true_lags = np.zeros(p_drv, dtype=np.int32)
    for idx, lag in [(0, 1), (4, 3), (8, 5), (12, 7)]:
        true_edges[idx] = 1
        true_lags[idx] = lag

    return X_obs.astype(np.float32), C.astype(np.float32), g1, g2, true_edges, true_lags


def main():
    parser = argparse.ArgumentParser(description="CF-DTLN Quickstart on Modulated Lorenz-96 (Task 4).")
    parser.add_argument("--steps", type=int, default=1100, help="Training iterations (1100 for full benchmark).")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--device", type=str, default="auto", help="'auto', 'cpu', or 'cuda:0'.")
    args = parser.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    t0 = time.time()

    K, p_drv, A_c = 10, 16, 4
    V = p_drv + 1
    X, C, g1, g2, true_edges, true_lags = simulate_modulated_l96(p_drv=p_drv, T=1600, seed=args.seed)
    T = len(X)
    ts = int(T * 0.8)

    # Strictly train-only z-score standardization
    Xz = (X - X[:ts].mean(0, keepdims=True)) / (X[:ts].std(0, keepdims=True) + 1e-8)
    Cz = (C - C[:ts].mean(0, keepdims=True)) / (C[:ts].std(0, keepdims=True) + 1e-8)

    # Strictly past-only windows X[t-K:t] predicting y[t] (lags 1..K)
    Xw = np.stack([Xz[t - K : t] for t in range(K, T)], axis=0).astype(np.float32)
    Yw = Xz[K:T, -1].astype(np.float32)
    Cw = np.stack([Cz[t - K + 1 : t + 1] for t in range(K, T)], axis=0).astype(np.float32)
    ntr = ts - K
    g1_t, g2_t = g1[K:], g2[K:]

    # Train-only AR(1) residualization for target persistence
    yp_tr = Xw[:ntr, -1, -1]
    phi_tr = float(np.dot(yp_tr, Yw[:ntr]) / max(np.dot(yp_tr, yp_tr), 1e-8))
    Ytr_res = torch.tensor(Yw[:ntr] - phi_tr * Xw[:ntr, -1, -1], device=device)
    Yva_res = torch.tensor(Yw[ntr:] - phi_tr * Xw[ntr:, -1, -1], device=device)
    Xw_t = torch.tensor(Xw[..., None], device=device)
    Cw_t = torch.tensor(Cw[..., None], device=device)

    torch.manual_seed(args.seed)
    set_relprop_recording(False)
    model = PredictModel(
        series_num=V, seq_len=K, d_model=64, n_head=4, n_layers=2, ffn_hidden=128,
        dropout=0.10, tau=1.0, use_geo=False, aux_num=A_c, static_dim=0,
        cond_gate=True, gate_hidden=40, gate_anom=True,
        lag_head=K, lag_head_anchor="zero", out_init="zero_centered",
    ).to(device)

    opts = build_optimizers(model, lr=1.5e-3, kernel_lr=2e-2, gate_lr=4e-3, weight_decay=2.5e-2)
    scheds = [torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=max(1, args.steps), eta_min=1e-5) for o in opts]

    best_vl, best_st = float("inf"), None
    gen = torch.Generator(device=device).manual_seed(args.seed)
    eval_every = max(50, args.steps // 10)
    for st in range(1, args.steps + 1):
        model.train()
        idx = torch.randint(0, ntr, (256,), generator=gen, device=device)
        pred = model(Xw_t[:ntr][idx], None, None, Cw_t[:ntr][idx], None)[:, 0, -1, 0]
        loss = F.mse_loss(pred, Ytr_res[idx])
        for o in opts:
            o.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        for o in opts:
            o.step()
        for sc in scheds:
            sc.step()
        if st % eval_every == 0 or st == args.steps:
            model.eval()
            with torch.no_grad():
                vl = F.mse_loss(model(Xw_t[ntr:], None, None, Cw_t[ntr:], None)[:, 0, -1, 0], Yva_res).item()
            if vl < best_vl:
                best_vl = vl
                best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_st)
    model.eval()
    with torch.no_grad():
        y_pred_va = phi_tr * Xw[ntr:, -1, -1] + model(Xw_t[ntr:], None, None, Cw_t[ntr:], None)[:, 0, -1, 0].cpu().numpy()
    reg_m = compute_regression_metrics(Yw[ntr:], y_pred_va)

    # -------------------------------------------------------------------------
    # Primary Attribution: Unified Single-Pass AttnLRP Distributed-Lag Recovery
    # -------------------------------------------------------------------------
    # In the full configuration, structural persistence automatically incorporates
    # the explicit LagHead kernel beta via parameter-free parallel path-energy
    # weighting, providing a single unified readout across spatial and non-spatial tasks.
    for p in model.parameters():
        p.requires_grad_(False)
    attr = compute_attnlrp_and_lag(
        model=model,
        x=Xw_t,
        target_idx=-1,
        aux=Cw_t,
        batch_size=128,
        min_lag=0,                 # Past-only window: tau = 0 corresponds to lag 1
        exclude_oldest=0,
        positive_only_lag=True,
        include_ig_crosscheck=False,
    )
    # Unified causal strength & distributed-lag peak (tau = 0 -> lag 1)
    scores_fused = attr["strength"][0, :p_drv]
    lag_est = attr["optimal_lag"][0, :p_drv].astype(np.int32) + 1
    ev = compute_causal_lag_metrics(
        scores=scores_fused,
        lag_est=lag_est,
        true_edges=true_edges,
        true_lags=true_lags,
        sens_t=attr["window_sensitivity_abs"][:, :p_drv],
        signed_t=attr["window_sensitivity_signed"][:, :p_drv, :],
        g1_true=g1_t,
        g2_true=g2_t,
    )
    ev_str = compute_causal_lag_metrics(attr["driver_share_str"][0, :p_drv], lag_est, true_edges, true_lags)
    ev_l1 = compute_causal_lag_metrics(attr["rank_abs_lrp"][0, :p_drv], lag_est, true_edges, true_lags)
    err_energy = float(np.abs(attr["strength"][0, :p_drv].sum() - attr["strength_in"][0, :p_drv].sum()))
    err_lag = float(np.max(np.abs(attr["lag_response"][0, :p_drv, :].sum(axis=-1) - attr["strength"][0, :p_drv])))

    print(f"\n=== CF-DTLN Modulated Lorenz-96 Results ({time.time() - t0:.1f}s, device={device}) ===")
    print(f"  Path Energy Wgts  : Encoder={attr['path_weight_enc'][0]:.3f} | LagHead={attr['path_weight_lh'][0]:.3f}")
    print(f"  Conservation Check: total energy err={err_energy:.2e} | lag sum err={err_lag:.2e}")
    print(f"  Unified Graph     : AUROC={ev['AUROC']:.3f} | AUPRC={ev['AUPRC']:.3f} | Best-F1={ev['Best_F1']:.3f}")
    print(f"    Struct / L1-LRP : Struct AUROC={ev_str['AUROC']:.3f} | Input L1-AttnLRP AUROC={ev_l1['AUROC']:.3f}")
    print(f"  Lag Recovery      : Lag-MAE={ev['Lag_MAE']:.2f} steps | Exact Hit={ev['Lag_Hit_pct']:.1f}%")
    print(f"  True Parents Lags : x0={lag_est[0]} (true 1), x4={lag_est[4]} (true 3), x8={lag_est[8]} (true 5), x12={lag_est[12]} (true 7)")
    print(f"  Dynamic Gate Track: Mod_rho={ev['Mod_rho']:.3f} | Sign-flip rho_sign={ev['Mod_Sign_rho']:.3f}")

    # -------------------------------------------------------------------------
    # Optional Secondary Cross-Check: Integrated Gradients (IG)
    # Note: Unified single-pass AttnLRP above is the primary attribution method in the paper.
    # Uncomment the lines below to run Integrated Gradients as an optional consistency check:
    #
    # ig_res = compute_ig_crosscheck(
    #     model=model, x=Xw_t, target_idx=-1, aux=Cw_t, steps=8, batch_size=256
    # )
    # scores_ig = ig_res["strength_ig"][0, :p_drv]
    # ev_ig = compute_causal_lag_metrics(scores_ig, lag_est, true_edges, true_lags)
    # print(f"  [Optional IG Cross-Check] AUROC={ev_ig['AUROC']:.3f} | AUPRC={ev_ig['AUPRC']:.3f} | Best-F1={ev_ig['Best_F1']:.3f}")
    # -------------------------------------------------------------------------


if __name__ == "__main__":
    main()

