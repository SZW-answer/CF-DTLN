#!/usr/bin/env python
"""General-purpose training script for CF-DTLN on custom gridded or multi-site datasets.

Expected input `.npz` file keys:
  - ``core``   : float32 array of shape ``(N_units, T, V)``, with candidate drivers in
                 ``0..V-2`` and the attribution target in ``V-1``.
  - ``aux``    : optional float32 array ``(N_units, T, A)`` of dynamic environmental conditions.
  - ``static`` : optional float32 array ``(N_units, S)`` of static geographic/physical attributes.
  - ``lat``    : optional float32 array ``(N_units,)`` in degrees (required if ``use_geo=True``).
  - ``lon``    : optional float32 array ``(N_units,)`` in degrees (required if ``use_geo=True``).

Example:
    python train.py --config configs/task1_vegetation_monthly.json --data my_eo.npz --out runs/my_run
"""

import argparse
import json
import pathlib
import time

import numpy as np
import torch
import torch.nn.functional as F

from cfdtln import (
    MinMaxScaler,
    PredictModel,
    ZScoreScaler,
    build_optimizers,
    build_sliding_windows,
    compute_regression_metrics,
    deseasonalize_climatology_detrend,
    set_relprop_recording,
    verify_zero_target_leakage,
)


def parse_args():
    p = argparse.ArgumentParser(description="Train CF-DTLN on a custom multivariate spatiotemporal dataset.")
    p.add_argument("--config", type=str, required=True, help="Path to JSON configuration file.")
    p.add_argument("--data", type=str, required=True, help="Path to input .npz dataset.")
    p.add_argument("--out", type=str, default="runs/cfdtln_run", help="Output directory for checkpoints and metrics.")
    p.add_argument("--val-frac", type=float, default=0.2, help="Fraction of spatial units held out for validation.")
    p.add_argument("--max-iters", type=int, default=None, help="Optional override for training iterations.")
    p.add_argument("--device", type=str, default="auto", help="'auto', 'cpu', or 'cuda:0'.")
    return p.parse_args()


def select_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def main():
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = select_device(args.device)

    seed = int(cfg["train"].get("seed", 42))
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    # 1. Load dataset
    raw = np.load(args.data, allow_pickle=True)
    core = np.asarray(raw["core"], dtype=np.float32)
    aux = np.asarray(raw["aux"], dtype=np.float32) if "aux" in raw.files else None
    static = np.asarray(raw["static"], dtype=np.float32) if "static" in raw.files else None
    lat = np.asarray(raw["lat"], dtype=np.float32) if "lat" in raw.files else None
    lon = np.asarray(raw["lon"], dtype=np.float32) if "lon" in raw.files else None

    n_units, T, V = core.shape
    n_aux = aux.shape[-1] if aux is not None else 0
    n_static = static.shape[-1] if static is not None else 0

    # Spatial unit split (zero overlap between train and held-out units)
    perm = rng.permutation(n_units)
    n_val = max(1, int(round(n_units * args.val_frac)))
    val_units = set(perm[:n_val].tolist())
    tr_units = np.array([u for u in range(n_units) if u not in val_units], dtype=np.int64)
    va_units = np.array(sorted(val_units), dtype=np.int64)

    # 2. Train-only preprocessing & normalization
    if cfg["data"].get("deseasonalize", "none") == "climatology_detrend":
        period = int(cfg["data"].get("season_period", 12))
        core = deseasonalize_climatology_detrend(core, period=period)
        if aux is not None:
            aux = deseasonalize_climatology_detrend(aux, period=period)

    scaler_kind = cfg["data"].get("scaler", "minmax_0.1_1.0")
    core_scaler = MinMaxScaler(0.1, 1.0) if scaler_kind.startswith("minmax") else ZScoreScaler()
    core_scaler.fit(core[tr_units])
    core_s = core_scaler.transform(core)

    aux_s = None
    aux_scaler = None
    if aux is not None:
        aux_scaler = MinMaxScaler(0.1, 1.0) if scaler_kind.startswith("minmax") else ZScoreScaler()
        aux_scaler.fit(aux[tr_units])
        aux_s = aux_scaler.transform(aux)

    static_s = None
    static_scaler = None
    if static is not None:
        static_scaler = ZScoreScaler().fit(static[tr_units])
        static_s = static_scaler.transform(static)

    # 3. Assemble sliding windows
    seq_len = int(cfg["window"]["seq_len"])
    win = build_sliding_windows(core_s, seq_len=seq_len, aux=aux_s, static=static_s, lat=lat, lon=lon)
    is_val = np.isin(win["unit_id"], va_units)
    tr_idx = np.where(~is_val)[0]
    va_idx = np.where(is_val)[0]
    print(f"[Data] Units={n_units} (train={len(tr_units)}, val={len(va_units)}) | Windows train={len(tr_idx)}, val={len(va_idx)}")

    # 4. Initialize CF-DTLN & anchor LagHead zero-anomaly reference
    model = PredictModel.from_config(cfg, n_core=V, n_aux=n_aux, n_static=n_static).to(device)
    if model.lag_head is not None and model.lag_head.anchor == "zero":
        zero_ref = core_scaler.transform(np.zeros((1, V), dtype=np.float32))[0, : V - 1]
        model.lag_head.set_zero_reference(torch.as_tensor(zero_ref, dtype=torch.float32))

    # Verify strict zero target leakage before training
    leak = verify_zero_target_leakage(
        model,
        x=torch.as_tensor(win["x"][va_idx[:16]]),
        target_idx=V - 1,
        lat=torch.as_tensor(win["lat"][va_idx[:16]]) if "lat" in win else None,
        lon=torch.as_tensor(win["lon"][va_idx[:16]]) if "lon" in win else None,
        aux=torch.as_tensor(win["aux"][va_idx[:16]]) if "aux" in win else None,
        static=torch.as_tensor(win["static"][va_idx[:16]]) if "static" in win else None,
    )
    assert leak == 0.0, f"Target leakage check failed: max diff = {leak}"
    print(f"[Model] Params={sum(p.numel() for p in model.parameters()):,} | Target leakage={leak:.1e} | Device={device}")

    # 5. Hybrid Muon + AdamW optimization
    tc = cfg["train"]
    max_iters = int(args.max_iters or tc.get("max_iters", 4000))
    batch_size = min(int(tc.get("batch_size", 512)), len(tr_idx))
    warmup = min(int(tc.get("warmup_iters", 200)), max(1, max_iters // 5))
    loss_scope = cfg["data"].get("loss_scope", "all_channels")

    opts = build_optimizers(
        model,
        lr=float(tc.get("lr", 3e-4)),
        kernel_lr=float(tc.get("kernel_lr", 1e-2)),
        gate_lr=float(tc.get("gate_lr", 3e-3)),
        weight_decay=float(tc.get("weight_decay", 0.05)),
    )
    scheds = []
    for opt in opts:
        if warmup > 0 and max_iters > warmup:
            scheds.append(
                torch.optim.lr_scheduler.SequentialLR(
                    opt,
                    [
                        torch.optim.lr_scheduler.LinearLR(opt, start_factor=1e-3, total_iters=warmup),
                        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_iters - warmup, eta_min=1e-6),
                    ],
                    milestones=[warmup],
                )
            )
        else:
            scheds.append(torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, max_iters), eta_min=1e-6))

    def get_batch(indices):
        xb = torch.as_tensor(win["x"][indices, :, :, None], device=device, dtype=torch.float32)
        yb = torch.as_tensor(win["y"][indices, None, :, None], device=device, dtype=torch.float32)
        lat_b = torch.as_tensor(win["lat"][indices], device=device, dtype=torch.float32) if "lat" in win else None
        lon_b = torch.as_tensor(win["lon"][indices], device=device, dtype=torch.float32) if "lon" in win else None
        aux_b = torch.as_tensor(win["aux"][indices, :, :, None], device=device, dtype=torch.float32) if "aux" in win else None
        st_b = torch.as_tensor(win["static"][indices], device=device, dtype=torch.float32) if "static" in win else None
        return xb, yb, lat_b, lon_b, aux_b, st_b

    set_relprop_recording(False)
    best_val = float("inf")
    best_state = None
    eval_every = max(50, max_iters // 10)
    t0 = time.time()

    for step in range(1, max_iters + 1):
        model.train()
        b = rng.choice(tr_idx, size=batch_size, replace=(len(tr_idx) < batch_size))
        xb, yb, lat_b, lon_b, aux_b, st_b = get_batch(b)
        pred = model(xb, lat_b if model.use_geo else None, lon_b if model.use_geo else None, aux_b, st_b)
        if loss_scope == "target_only":
            loss = F.mse_loss(pred[:, 0, -1, 0], yb[:, 0, -1, 0])
        else:
            loss = F.mse_loss(pred, yb)

        for opt in opts:
            opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        for opt in opts:
            opt.step()
        for sc in scheds:
            sc.step()

        if step % eval_every == 0 or step == max_iters:
            model.eval()
            val_losses = []
            with torch.no_grad():
                for i in range(0, len(va_idx), 1024):
                    xv, yv, lv, lov, av, sv = get_batch(va_idx[i : i + 1024])
                    pv = model(xv, lv if model.use_geo else None, lov if model.use_geo else None, av, sv)
                    vl = F.mse_loss(pv[:, 0, -1, 0], yv[:, 0, -1, 0]) if loss_scope == "target_only" else F.mse_loss(pv, yv)
                    val_losses.append(float(vl.item()))
            mean_vl = float(np.mean(val_losses))
            if mean_vl < best_val:
                best_val = mean_vl
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"  [iter {step:5d}/{max_iters}] train_mse={loss.item():.6f} | val_mse={mean_vl:.6f} ({time.time()-t0:.1f}s)")

    # 6. Final validation metrics in physical units & save checkpoint
    model.load_state_dict(best_state)
    model.eval()
    preds_va = []
    with torch.no_grad():
        for i in range(0, len(va_idx), 1024):
            xv, _, lv, lov, av, sv = get_batch(va_idx[i : i + 1024])
            pv = model(xv, lv if model.use_geo else None, lov if model.use_geo else None, av, sv)
            preds_va.append(pv[:, 0, -1, 0].cpu().numpy())
    y_pred_phys = core_scaler.inverse(np.concatenate(preds_va), idx=V - 1)
    y_true_phys = core_scaler.inverse(win["y"][va_idx, -1], idx=V - 1)
    metrics = compute_regression_metrics(y_true_phys, y_pred_phys)
    print(f"[Val Metrics] R2={metrics['R2']:.4f} | RMSE={metrics['RMSE']:.5f} | MAE={metrics['MAE']:.5f} | CC={metrics['CC']:.4f}")

    ckpt_path = out_dir / "best.pt"
    torch.save(
        {
            "model": best_state,
            "config": cfg,
            "n_core": V,
            "n_aux": n_aux,
            "n_static": n_static,
            "scalers": {
                "core": core_scaler.to_dict(),
                "aux": None if aux_scaler is None else aux_scaler.to_dict(),
                "static": None if static_scaler is None else static_scaler.to_dict(),
            },
            "val_metrics": metrics,
        },
        ckpt_path,
    )
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"[Saved] Checkpoint -> {ckpt_path}")


if __name__ == "__main__":
    main()

