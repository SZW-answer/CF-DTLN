# CF-DTLN: Conditional Fusion Deep Temporal Lag Network

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-orange.svg)

---

## 💡 Framework Overview

**CF-DTLN** is a general-purpose PyTorch framework for **condition-modulated causal strength attribution and distributed-lag modeling in multivariate time-series engineering**.

> **Not Limited to Earth Observations**: Although showcased on multisource Earth observation and hydrology case studies below, CF-DTLN is **domain-agnostic** and directly applicable to any engineering or scientific system where candidate drivers exert **delayed (distributed-lag) effects** whose strength or polarity changes with **operating regimes, dynamic boundary conditions, or static unit attributes**. Spatial coordinates `(lat, lon)` are strictly optional (`use_geo=False` for non-spatial tasks).

Rather than concatenating contextual variables as extra candidate drivers, CF-DTLN cleanly separates **core driver–target series (`core`)** from **dynamic regime/boundary conditions (`aux`)**, **static unit attributes (`static`)**, and **optional spatial coordinates (`lat`, `lon`)**:

| Domain / Engineering Scenario | Core Drivers & Target (`core`) | Dynamic Conditions (`aux`, optional) | Static Metadata (`static`, optional) | Spatial (`lat, lon`) |
|---|---|---|---|---|
| **Industrial Process & Smart Manufacturing** | Feedstocks, actuator setpoints, control inputs -> product quality / yield | Ambient state, load regime, operating mode | Reactor / equipment specs, line ID features | Optional (`use_geo=False`) |
| **Energy, Power Grids & HVAC / Battery** | Solar/wind dispatch, charge current, thermal load -> grid frequency / SoH | Weather state, tariff regime, operating temperature | Plant capacity, battery chemistry, building type | Optional |
| **Earth, Hydrology & Environmental Systems** | Precipitation, groundwater, runoff, radiation -> EVI / SIF / GPP / water table / NEE | Air temperature, LST, soil moisture, VPD | Elevation (DEM), depth, soil/land-cover class | Enabled (`use_geo=True`) |
| **Biomedical, Ecological & Nonlinear Dynamics** | Multi-channel stimuli, physiological/chaotic drivers -> clinical or state response | External regime gates, circadian / stress state | Subject / site covariates | Optional (`use_geo=False`) |

---

## 🖼️ Model Architecture

<p align="center">
  <img src="PaperFigure/Fig.1.png" alt="Model Architecture" width="900"/>
</p>

*Figure 1: Overall architecture of the CF-DTLN framework.*

<p align="center">
  <img src="PaperFigure/Fig.3.png" alt="Causal-Driven Intensity and Lag Quantification" width="900"/>
</p>

*Figure 2: Target-oriented causal strength and distributed-lag quantification.*

---

## ✨ Key Features

- **Strict Temporal Precedence & Zero Target Leakage**: Combines lower-triangular **Lag-Aware Convolutions (`LAC`)**, layer-specific causal shift masks, causal temporal normalization (`TimeNorm`), and **Multivariate Causal Attention (`CA`)** with learnable pairwise masks so future target values never leak into predictions or attributions.
- **Conditional Modulation Fusion (`CMF`) & Dynamic Gating (`CondGate`)**: Injects dynamic regimes (`aux`), static unit attributes (`static`), and optional spatial coordinates (`GeoPE`) strictly as modulators via FiLM and bounded condition gates without confounding candidate driver paths.
- **Explicit Distributed-Lag Head (`LagHead`)**: Pairs the causal encoder with an unconstrained, zero-anomaly-anchored distributed-lag head to capture long-memory lag responses as well as regime-induced sign reversals.
- **Single-Pass AttnLRP Distributed-Lag Attribution**: Extracts normalized driver shares, causal strength, full distributed-lag response curves, optimal response lags, and dynamic condition modulation in a single reference-calibrated AttnLRP backward pass (with an optional Integrated Gradients cross-check commented out in the API/CLI).
- **Domain-Agnostic `.npz` Pipeline + Self-Contained Benchmark**: Works out of the box on any `(N_units, T, V)` multivariate time-series array on CPU or GPU.

---

## 📂 Project Structure

```text
CF-DTLN/
├── cfdtln/                             # Unified PyTorch package (single source of truth)
│   ├── __init__.py                     # Public package API
│   ├── layers.py                       # Causal TimeNorm and relevance-propagating layers
│   ├── model.py                        # PredictModel (CF-DTLN): GeoPE, CMF, LAC, CondGate, CA, LagHead
│   ├── attribution.py                  # Primary AttnLRP distributed-lag attribution + optional IG cross-check
│   ├── optim.py                        # Hybrid Muon + AdamW optimizer with lag/gate parameter groups
│   ├── data.py                         # Train-only deseasonalization, scaling, sliding windows, leakage test
│   └── metrics.py                      # Regression, causal graph (AUROC/AUPRC/F1), lag, and gate metrics
├── configs/                            # Reference task configurations (spatial & non-spatial)
│   ├── task1_vegetation_monthly.json   # Monthly remote-sensing vegetation dynamics (spatial, lag_head=21)
│   ├── task2_groundwater_1km.json      # 1-km monthly groundwater & wells (spatial, target_only)
│   ├── task3_fluxnet_daily.json        # Daily eddy-covariance flux network (min_lag=0)
│   └── task4_modulated_l96.json        # Non-spatial condition-modulated Lorenz-96 (use_geo=False)
├── examples/                           # Self-contained runnable examples (no external data required)
│   ├── quickstart_modulated_l96.py     # Non-spatial nonlinear dynamical benchmark with sign-flip gates
│   └── demo_custom_eo_grid.py          # Multi-unit spatiotemporal conditioned demo
├── assets/
│   └── benchmark_comparison.png        # Reference reproduction comparison figure
├── DataProcess/                        # Optional NetCDF / GDB geospatial preprocessing utilities
├── PaperFigure/                        # Case-study figures (Earth observation application)
├── Result/                             # Case-study training curves
├── reproduce_benchmark.py              # One-command reproduction: linear refs + ablation + multi-unit check
├── train.py                            # General-purpose training CLI for any custom .npz dataset
├── interpret.py                        # Standalone AttnLRP + distributed-lag attribution CLI
├── requirements.txt                    # Python dependencies
└── README.md                           # Documentation
```

---

## ⚡ One-Command Reproduction

Run the self-contained benchmark (zero external data download required) reproducing the condition-modulated Lorenz-96 cumulative ablation (`CA+LAC Backbone` -> `+ CMF` -> `+ CondGate` -> `CF-DTLN Full`) alongside standard linear references (`OLS-VAR`, `LASSO-VAR`) and a multi-unit conditioned distributed-lag check:

```bash
# Install dependencies (Python 3.10+, PyTorch >= 2.1)
pip install -r requirements.txt

# Default one-command reproduction (saves CSV, Markdown summary, and comparison figure to results/reproduction/)
python reproduce_benchmark.py

# Fast CPU smoke test
python reproduce_benchmark.py --fast

# Full 5-seed protocol on GPU
python reproduce_benchmark.py --steps 1100 --seeds 0 1 2 3 4 --device cuda:0
```

<p align="center">
  <img src="assets/benchmark_comparison.png" alt="CF-DTLN One-Command Reproduction Comparison" width="900"/>
</p>

---

## 🚀 Quick Start: General-Purpose Time-Series Engineering

### 1. Run Standalone Examples (No Data Download Required)

```bash
# Non-spatial nonlinear system with dynamic regime & sign-flip gating (use_geo=False)
python examples/quickstart_modulated_l96.py --steps 1100 --seed 0

# Multi-unit conditioned time-series demo (with dynamic conditions + static unit metadata)
python examples/demo_custom_eo_grid.py --steps 300
```

### 2. Train & Interpret on Your Own Dataset (`.npz`)

Prepare any multivariate time-series dataset as an `.npz` file with:
- `core`: `(N_units, T, V)` — candidate drivers in `0..V-2`, target series in `V-1`
- `aux` *(optional)*: `(N_units, T, A)` — dynamic regime / boundary conditions
- `static` *(optional)*: `(N_units, S)` — static unit / device / site attributes
- `lat`, `lon` *(optional)*: `(N_units,)` — spatial coordinates (omit and set `"use_geo": false` for non-spatial tasks)

```bash
# Train CF-DTLN (use task4_modulated_l96.json as a non-spatial template, or task1-3 for spatial tasks)
python train.py \
  --config configs/task4_modulated_l96.json \
  --data path/to/your_dataset.npz \
  --out runs/my_experiment

# Extract primary AttnLRP driver shares, distributed-lag curves, optimal lags, and condition modulation
python interpret.py \
  --ckpt runs/my_experiment/best.pt \
  --data path/to/your_dataset.npz \
  --out runs/my_experiment/attribution.npz
```

### 3. Python API

```python
import torch
from cfdtln import (
    PredictModel,
    compute_attnlrp_and_lag,     # Primary AttnLRP distributed-lag attribution
    compute_ig_crosscheck,       # Optional secondary cross-check (not primary)
)

# Example: non-spatial industrial / engineering model (set use_geo=True if passing lat, lon)
model = PredictModel(
    series_num=5, seq_len=16, d_model=128, n_head=4, n_layers=3, ffn_hidden=256,
    use_geo=False, aux_num=3, static_dim=4, cond_gate=True, lag_head=12,
)

# 1. Primary Attribution: Single-Pass AttnLRP + Distributed-Lag Recovery
for p in model.parameters():
    p.requires_grad_(False)

attr = compute_attnlrp_and_lag(
    model=model,
    x=x_windows,              # (N, K, V)
    target_idx=-1,
    aux=aux_windows,          # (N, K, A) optional dynamic conditions
    static=static_attrs,      # (N, S)    optional static attributes
    unit_ids=unit_ids,        # (N,)      unit / device / site index (optional)
    min_lag=1,                # 1 for strictly delayed lags; 0 to include instantaneous lag 0
    exclude_oldest=2,         # Exclude window-edge boundary lags
)

driver_shares = attr["driver_share"]          # (P, V)    normalized driver shares
strength      = attr["strength"]              # (P, V)    causal driver strength
lag_dist      = attr["lag_dist"]              # (P, V, K) normalized lag distribution
lag_response  = attr["lag_response"]          # (P, V, K) distributed-lag response curve
optimal_lags  = attr["optimal_lag"]           # (P, V)    optimal response lag per unit and driver
mod_corr      = attr["modulation_r"]          # (P, V, A) dynamic condition modulation correlation

# 2. Optional Secondary Cross-Check: Integrated Gradients (IG; Sundararajan et al., 2017)
# AttnLRP above is the primary attribution method. Uncomment below only if an IG cross-check is desired:
#
# ig = compute_ig_crosscheck(
#     model=model, x=x_windows, target_idx=-1,
#     aux=aux_windows, static=static_attrs,
#     unit_ids=unit_ids, steps=8,
# )
# ig_shares = ig["driver_share_ig"]
```

---

## 🌍 Earth Observation Case Study & Public Resources

To illustrate CF-DTLN on large-scale spatiotemporal remote-sensing and hydrological time series (arid inland river basins of northwestern China), the following study datasets, pre-trained weights, and diagnostic visualizations are provided:

- **Study Dataset (NetCDF)**: [Google Drive (Dataset)](https://drive.google.com/drive/folders/1uhKd9bLV0STThBY2oCAPzQohgOUrii6R?usp=drive_link)
- **Pre-trained Weights**: [Google Drive (Model Weights)](https://drive.google.com/drive/folders/1vmQ09UPTEiQyzCxvjfiybx8pjSJ4QImz?usp=drive_link)
- **Quantified Lag & Intensity Maps (NC Result)**: [Google Drive (NC Result)](https://drive.google.com/file/d/1wIHpxKPSLCewfsJcIE5rV3shea-QZ0mY/view?usp=sharing)
- **Regional Groundwater Monitoring Wells**: Obtained under institutional data-sharing agreements and not redistributed directly; `configs/task2_groundwater_1km.json` and `examples/demo_custom_eo_grid.py` provide direct templates for running the pipeline on custom hydrogeological datasets.

### GPP Hybrid Muon + AdamW Training Dynamics

<p align="center">
  <img src="PaperFigure/Fig.5.png" alt="GPP Training and Ablation Results" width="800"/>
</p>

*Figure: Ablation results and predictive performance of GPP training.*

<p align="center">
  <img src="Result/training_validation_loss_zoom.png" alt="Training and Validation Loss" width="800"/>
</p>

*Figure: Training and validation loss convergence.*

<p align="center">
  <img src="Result/training_validation_rmse_zoom.png" alt="Training and Validation RMSE" width="800"/>
</p>

<p align="center">
  <img src="PaperFigure/C3.png" alt="Accuracy Verification" width="900"/>
</p>

*Figure: Accuracy verification.*

### Spatial Attribution & Distributed-Lag Visualizations

<p align="center">
  <img src="PaperFigure/Figure/Fig7.png" alt="Causal Results Map Fig 7" width="900"/>
</p>
<p align="center">
  <img src="PaperFigure/Figure/Fig14.png" alt="Causal Results Map Fig 14" width="900"/>
</p>
<p align="center">
  <img src="PaperFigure/Figure/Fig15.png" alt="Causal Results Map Fig 15" width="900"/>
</p>
<p align="center">
  <img src="PaperFigure/Figure/Fig18.png" alt="Causal Results Map Fig 18" width="900"/>
</p>

*Spatial distribution of discovered causal strengths and lag responses.*

> **Empirical interpretation**: Attribution outputs quantify Granger-style conditional predictive contributions given the conditioning context rather than interventional causal effects.

---

## 📜 License

This project is licensed under the [MIT License](LICENSE).

## 🙏 Acknowledgements

This work builds upon and references:
- [CausalFormer](https://arxiv.org/abs/2406.16708) — Causal Transformer architecture and RRP methodology
- [AttnLRP](https://arxiv.org/abs/2402.05602) — Attention-aware Layer-wise Relevance Propagation
- [FiLM](https://arxiv.org/abs/1709.07871) — Feature-wise Linear Modulation (AAAI 2018)
- [Muon Optimizer](https://github.com/KellerJordan/Muon) — Newton-Schulz orthogonalized momentum optimizer

We also acknowledge the providers of the public Earth observation and flux datasets used in the case studies:
- [CSR GRACE/GRACE-FO](https://www2.csr.utexas.edu/) for Terrestrial Water Storage Anomaly data.
- [NASA GES DISC](https://disc.gsfc.nasa.gov/datasets/) for GLDAS 2.1 products (SMA, SWEA, PCWA).
- [NASA MODIS](https://modis.gsfc.nasa.gov/) for EVI and LST products.
- [NOAA](https://www.ngdc.noaa.gov/) for SRTM Digital Elevation Data.
- [Wuhan University (WHU)](http://irsip.whu.edu.cn/resources/CLCD.php) for the CLCD Land Use/Land Cover dataset.
- [GLEAM](https://www.gleam.eu/) for evaporation and soil moisture products.
- [Copernicus Climate Change Service (C3S)](https://cds.climate.copernicus.eu/datasets/) for ERA5-Land monthly data.
- [University of New Hampshire (UNH)](http://globalecology.unh.edu/) for OCO-2 SIF-based GPP (GOSIF, GPP) products.
- [FLUXNET2015](https://fluxnet.org/data/fluxnet2015-dataset/) for global eddy-covariance carbon flux observations.
