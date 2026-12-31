"""CF-DTLN: Conditional Fusion Deep Temporal Lag Network.

Reference implementation for:
  Z. Shi, C. Zhao, F. Shi, X. Dou, K. Wang, and X. Kong,
  "An Interpretable Geo-Conditioned Fusion Deep Temporal Lag Network for
   Modeling Causal Strengths and Lag Responses in Earth Observations,"
  IEEE Transactions on Geoscience and Remote Sensing (TGRS).
"""

from .attribution import (
    attnlrp_rules,
    compute_attnlrp_and_lag,
    compute_distributed_lag_attribution,
    compute_ig_crosscheck,
    extract_optimal_lag,
    extract_com_lag,
)
from .data import (
    MinMaxScaler,
    ZScoreScaler,
    build_sliding_windows,
    deseasonalize_climatology_detrend,
    scaler_from_dict,
    verify_zero_target_leakage,
)
from .layers import set_relprop_recording
from .metrics import compute_causal_lag_metrics, compute_regression_metrics
from .model import CFDTLN, PredictModel
from .optim import Muon, build_optimizers

__version__ = "1.0.0"

__all__ = [
    "CFDTLN",
    "PredictModel",
    "Muon",
    "build_optimizers",
    "set_relprop_recording",
    "attnlrp_rules",
    "compute_attnlrp_and_lag",
    "compute_distributed_lag_attribution",
    "compute_ig_crosscheck",
    "extract_optimal_lag",
    "extract_com_lag",
    "MinMaxScaler",
    "ZScoreScaler",
    "scaler_from_dict",
    "deseasonalize_climatology_detrend",
    "build_sliding_windows",
    "verify_zero_target_leakage",
    "compute_regression_metrics",
    "compute_causal_lag_metrics",
]

