"""Evaluation metrics for forecasting, causal graph discovery, lag recovery, and modulation."""

from typing import Dict, Optional

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute standard regression metrics (R2, RMSE, MAE, Pearson CC)."""
    y = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.asarray(y_pred, dtype=np.float64).ravel()
    mask = np.isfinite(y) & np.isfinite(p)
    y, p = y[mask], p[mask]
    if y.size == 0:
        return {"R2": float("nan"), "RMSE": float("nan"), "MAE": float("nan"), "CC": float("nan"), "N": 0}
    err = y - p
    ss_res = float(np.sum(err * err))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    rmse = float(np.sqrt(np.mean(err * err)))
    mae = float(np.mean(np.abs(err)))
    cc = float(np.corrcoef(y, p)[0, 1]) if (y.std() > 1e-12 and p.std() > 1e-12) else float("nan")
    return {"R2": r2, "RMSE": rmse, "MAE": mae, "CC": cc, "N": int(y.size)}


def compute_causal_lag_metrics(
    scores: np.ndarray,
    lag_est: np.ndarray,
    true_edges: np.ndarray,
    true_lags: np.ndarray,
    sens_t: Optional[np.ndarray] = None,
    signed_t: Optional[np.ndarray] = None,
    g1_true: Optional[np.ndarray] = None,
    g2_true: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute ground-truth causal discovery, lag recovery, and dynamic gate-tracking metrics.

    Args:
        scores: Candidate driver scores of shape ``(P,)``.
        lag_est: Estimated optimal lags (1-indexed) of shape ``(P,)``.
        true_edges: Binary ground-truth parent indicators of shape ``(P,)``.
        true_lags: Ground-truth lags for true parents (0 for non-parents) of shape ``(P,)``.
        sens_t: Optional time-resolved unsigned driver sensitivity ``(N, P)``.
        signed_t: Optional time-resolved signed lag sensitivity ``(N, P, K)`` (index 0 = lag 1).
        g1_true: Optional ground-truth sign-reversing gate series ``(N,)``.
        g2_true: Optional ground-truth threshold gate series ``(N,)``.
    """
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(true_edges, dtype=np.int32)
    l_hat = np.asarray(lag_est, dtype=np.int32)
    l_true = np.asarray(true_lags, dtype=np.int32)

    auroc = float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else float("nan")
    auprc = float(average_precision_score(y, s)) if len(np.unique(y)) > 1 else float("nan")

    # Best F1 across all unique score thresholds
    best_f1 = 0.0
    for thr in np.unique(s):
        pred = (s >= thr).astype(np.int32)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        if tp > 0:
            f1 = 2.0 * tp / (2.0 * tp + fp + fn)
            if f1 > best_f1:
                best_f1 = f1

    pos = np.where(y == 1)[0]
    lag_err = np.abs(l_hat[pos] - l_true[pos])
    lag_mae = float(np.mean(lag_err)) if pos.size > 0 else float("nan")
    lag_hit_pct = float(100.0 * np.mean(lag_err == 0)) if pos.size > 0 else float("nan")

    out = {
        "AUROC": auroc,
        "AUPRC": auprc,
        "Best_F1": float(best_f1),
        "Lag_MAE": lag_mae,
        "Lag_Hit_pct": lag_hit_pct,
    }

    # Optional dynamic gate-tracking correlations (Modulated Lorenz-96 Task 4)
    if sens_t is not None and g1_true is not None and g2_true is not None:
        r_list = []
        for idx, g_ref in [(0, np.abs(g1_true)), (4, np.abs(g1_true)), (8, g2_true), (12, g2_true)]:
            if idx < sens_t.shape[1] and np.std(sens_t[:, idx]) > 1e-12:
                r_list.append(float(spearmanr(sens_t[:, idx], g_ref)[0]))
        out["Mod_rho"] = float(np.nanmean(r_list)) if r_list else float("nan")

    if signed_t is not None and g1_true is not None:
        s_list = []
        for idx, l_idx in [(0, 0), (4, 2)]:
            if idx < signed_t.shape[1] and l_idx < signed_t.shape[2]:
                sig = signed_t[:, idx, l_idx]
                if np.std(sig) > 1e-12:
                    s_list.append(abs(float(spearmanr(sig, g1_true)[0])))
        out["Mod_Sign_rho"] = float(np.nanmean(s_list)) if s_list else float("nan")

    return out

