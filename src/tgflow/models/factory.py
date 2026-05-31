"""Fabrica de modelos por nombre (config-driven)."""
from __future__ import annotations

import torch.nn as nn

from .baselines import GRUForecaster, MLPForecaster, StaticGCN
from .tgnn import TGCN

ANALYTICAL_BASELINES = ["persistence", "seasonal_naive", "historical_mean"]


def is_analytical(name: str) -> bool:
    return name in ANALYTICAL_BASELINES


def build_model(name: str, cfg, in_dim: int, out_dim: int, window: int) -> nn.Module:
    """Crea un modelo entrenable por nombre usando los hiperparametros del config."""
    m = cfg.model
    h, k, nl, do = m.hidden_dim, m.gnn_k, m.gnn_layers, m.dropout
    if name in ("tgcn", "gconvgru"):
        return TGCN(in_dim, h, out_dim, k_hops=k, n_layers=nl, dropout=do)
    if name == "static_gcn":
        return StaticGCN(in_dim, h, out_dim, k_hops=k, n_layers=max(2, nl), dropout=do)
    if name == "gru":
        return GRUForecaster(in_dim, h, out_dim, n_layers=1, dropout=do)
    if name == "mlp":
        return MLPForecaster(in_dim, window, h, out_dim, dropout=do)
    raise ValueError(f"modelo entrenable desconocido: {name}")
