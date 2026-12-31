#!/usr/bin/env python
"""Standalone attribution CLI: Single-Pass AttnLRP Distributed-Lag Attribution (+ optional IG).

Runs target-oriented attribution on a trained CF-DTLN checkpoint (both full configuration
with LagHead and base configuration without LagHead) in a single reference-calibrated
AttnLRP backward pass, exporting:
  - Input-side AttnLRP strengths, shares, lag spectrum, and polarity trajectories.
  - Structural-side layerwise persistence on attention weights, causal lag kernels, and
    LagHead weights via log-domain cross-layer geometric aggregation.
  - Parameter-free fused causal strengths, shares, normalized lag distributions, and
    energy-conserving distributed-lag response curves.
  - Optimal response lag field and center-of-mass lag.
  - Optional Integrated Gradients (IG) secondary cross-check (--with-ig; off by default).

Example:
    python interpret.py --ckpt runs/my_run/best.pt --data my_eo.npz --out runs/my_run/attribution.npz
"""

import argparse
import pathlib

import numpy as np
import torch

from cfdtln import (
    MinMaxScaler,
    PredictModel,
    ZScoreScaler,
    build_sliding_windows,
    compute_attnlrp_and_lag,
    compute_ig_crosscheck,
    deseasonalize_climatology_detrend,
    scaler_from_dict,
)


def parse_args():
    p = argparse.ArgumentParser(description="Run unified single-pass AttnLRP distributed-lag attribution.")
    p.add_argument("--ckpt", type=str, required=True, help="Path to trained checkpoint (best.pt).")
    p.add_argument("--data", type=str, required=True, help="Path to input .npz dataset.")
    p.add_argument("--out", type=str, default="attribution_results.npz", help="Output .npz path.")
    p.add_argument("--batch-size", type=int, default=128, help="Attribution batch size.")
    p.add_argument(
        "--with-ig",
        action="store_true",
        help="Optional secondary cross-check: also compute Integrated Gradients (not primary; AttnLRP is default).",
    )
    p.add_argument("--ig-steps", type=int, default=8, help="Midpoint integration steps when --with-ig is enabled.")
    p.add_argument("--device", type=str, default="auto", help="'auto', 'cpu', or 'cuda:0'.")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device)
    )

    try:
        ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(args.ckpt, map_location=device)

    cfg = ckpt["config"]
    model = PredictModel.from_config(
        cfg, n_core=ckpt["n_core"], n_aux=ckpt["n_aux"], n_static=ckpt["n_static"]
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    raw = np.load(args.data, allow_pickle=True)
    core = np.asarray(raw["core"], dtype=np.float32)
    aux = np.asarray(raw["aux"], dtype=np.float32) if "aux" in raw.files else None
    static = np.asarray(raw["static"], dtype=np.float32) if "static" in raw.files else None
    lat = np.asarray(raw["lat"], dtype=np.float32) if "lat" in raw.files else None
    lon = np.asarray(raw["lon"], dtype=np.float32) if "lon" in raw.files else None

    if cfg["data"].get("deseasonalize", "none") == "climatology_detrend":
        period = int(cfg["data"].get("season_period", 12))
        core = deseasonalize_climatology_detrend(core, period=period)
        if aux is not None:
            aux = deseasonalize_climatology_detrend(aux, period=period)

    saved_scalers = ckpt.get("scalers")
    scaler_kind = cfg["data"].get("scaler", "minmax_0.1_1.0")
    if saved_scalers and saved_scalers.get("core") is not None:
        core_s = scaler_from_dict(saved_scalers["core"]).transform(core)
        aux_s = (
            scaler_from_dict(saved_scalers["aux"]).transform(aux)
            if (aux is not None and saved_scalers.get("aux") is not None)
            else None
        )
        static_s = (
            scaler_from_dict(saved_scalers["static"]).transform(static)
            if (static is not None and saved_scalers.get("static") is not None)
            else None
        )
    else:
        core_s = (MinMaxScaler(0.1, 1.0) if scaler_kind.startswith("minmax") else ZScoreScaler()).fit(core).transform(core)
        aux_s = (
            (MinMaxScaler(0.1, 1.0) if scaler_kind.startswith("minmax") else ZScoreScaler()).fit(aux).transform(aux)
            if aux is not None
            else None
        )
        static_s = ZScoreScaler().fit(static).transform(static) if static is not None else None

    win = build_sliding_windows(
        core_s, seq_len=int(cfg["window"]["seq_len"]), aux=aux_s, static=static_s, lat=lat, lon=lon
    )
    x_t = torch.as_tensor(win["x"], dtype=torch.float32)
    aux_t = torch.as_tensor(win["aux"], dtype=torch.float32) if "aux" in win else None
    st_t = torch.as_tensor(win["static"], dtype=torch.float32) if "static" in win else None
    lat_t = torch.as_tensor(win["lat"], dtype=torch.float32) if "lat" in win else None
    lon_t = torch.as_tensor(win["lon"], dtype=torch.float32) if "lon" in win else None
    uid_t = torch.as_tensor(win["unit_id"], dtype=torch.long)

    wcfg = cfg["window"]
    acfg = cfg.get("attribution", {})

    # 1. Primary Attribution: Single-Pass AttnLRP Distributed-Lag Attribution
    results = compute_attnlrp_and_lag(
        model=model,
        x=x_t,
        target_idx=-1,
        lat=lat_t,
        lon=lon_t,
        aux=aux_t,
        static=st_t,
        unit_ids=uid_t,
        batch_size=args.batch_size,
        min_lag=int(wcfg.get("min_lag", 1)),
        exclude_oldest=int(wcfg.get("exclude_oldest", 0)),
        positive_only_lag=bool(acfg.get("positive_only_lag", True)),
        include_ig_crosscheck=False,  # Primary protocol uses AttnLRP; IG is optional below.
    )

    # 2. Optional Secondary Cross-Check: Integrated Gradients (IG; Sundararajan et al., 2017)
    # Note: The single-pass AttnLRP distributed-lag formulation above is the primary method.
    # Uncomment the block below (or pass `--with-ig`) only if an IG cross-check is desired:
    #
    # ig_out = compute_ig_crosscheck(
    #     model=model, x=x_t, target_idx=-1, lat=lat_t, lon=lon_t,
    #     aux=aux_t, static=st_t, unit_ids=uid_t,
    #     steps=args.ig_steps, batch_size=args.batch_size,
    # )
    # results.update(ig_out)
    if args.with_ig:
        ig_out = compute_ig_crosscheck(
            model=model,
            x=x_t,
            target_idx=-1,
            lat=lat_t,
            lon=lon_t,
            aux=aux_t,
            static=st_t,
            unit_ids=uid_t,
            steps=args.ig_steps,
            batch_size=args.batch_size,
        )
        results.update(ig_out)

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **results)

    mean_share = np.nanmean(results["driver_share"], axis=0)[:-1] * 100.0
    mean_share_in = np.nanmean(results["driver_share_in"], axis=0)[:-1] * 100.0
    mean_share_str = np.nanmean(results["driver_share_str"], axis=0)[:-1] * 100.0
    med_lags = np.nanmedian(np.where(results["optimal_lag"][:, :-1] >= 0, results["optimal_lag"][:, :-1], np.nan), axis=0)
    print(f"[Attribution Saved] {out_path}")
    print(f"  Unified Driver Share (%)  : {np.round(mean_share, 2)}")
    print(f"    Input-Side Share (%)    : {np.round(mean_share_in, 2)}")
    print(f"    Structural Share (%)    : {np.round(mean_share_str, 2)}")
    print(f"  Median Optimal Lag        : {np.round(med_lags, 2)}")
    if "optimal_lag_head" in results:
        med_lh = np.nanmedian(np.where(results["optimal_lag_head"] >= 0, results["optimal_lag_head"], np.nan), axis=0)
        print(f"  Median LagHead Lag Ref    : {np.round(med_lh, 2)}")


if __name__ == "__main__":
    main()
