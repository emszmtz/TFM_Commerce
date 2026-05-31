"""Baselines y ablations para situar el TGCN.

Entrenables (misma interfaz forward(X, A) -> [B, N, S]):
    StaticGCN  : GCN sobre el ultimo snapshot (sin componente temporal -> ablacion del tiempo)
    GRUForecaster : GRU por nodo sin grafo (ablacion del grafo)
    MLPForecaster : MLP sobre la ventana aplanada (sin grafo ni recurrencia)

Analiticos (sin parametros; se evaluan directamente sobre el objetivo):
    persistence    : y_hat[t] = y[t-1]
    seasonal_naive : y_hat[t] = y[t-12]
    historical_mean: media de los meses de train
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .layers import DenseGCNLayer


class StaticGCN(nn.Module):
    """GCN sobre el ultimo snapshot de la ventana (sin dinamica temporal)."""

    def __init__(self, in_dim, hidden, out_dim, k_hops=2, n_layers=2, dropout=0.2):
        super().__init__()
        dims = [in_dim] + [hidden] * n_layers
        self.layers = nn.ModuleList(
            [DenseGCNLayer(dims[i], dims[i + 1], k_hops) for i in range(n_layers)]
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, out_dim)

    def forward(self, X, A):
        x, a = X[:, -1], A[:, -1]
        for layer in self.layers:
            x = torch.relu(layer(x, a))
            x = self.dropout(x)
        return self.head(x)


class GRUForecaster(nn.Module):
    """GRU sobre la serie de features de cada nodo (ignora el grafo)."""

    def __init__(self, in_dim, hidden, out_dim, n_layers=1, dropout=0.2):
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden, num_layers=n_layers, batch_first=True,
                          dropout=dropout if n_layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, out_dim))

    def forward(self, X, A):
        B, W, N, F = X.shape
        x = X.permute(0, 2, 1, 3).reshape(B * N, W, F)
        out, _ = self.gru(x)
        y = self.head(out[:, -1])
        return y.reshape(B, N, -1)


class MLPForecaster(nn.Module):
    """MLP sobre la ventana aplanada por nodo (ni grafo ni recurrencia)."""

    def __init__(self, in_dim, window, hidden, out_dim, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim * window, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, X, A):
        B, W, N, F = X.shape
        x = X.permute(0, 2, 1, 3).reshape(B * N, W * F)
        return self.net(x).reshape(B, N, -1)


# --------------------------------------------------------------------------- #
# Baselines analiticos (operan sobre log1p(Y) estandarizado, en el espacio del
# objetivo). Devuelven predicciones [n_targets, N, S] alineadas con target_idx.
# --------------------------------------------------------------------------- #
def analytical_predictions(name: str, Ys: np.ndarray, target_idx: np.ndarray,
                           train_idx: np.ndarray, window: int) -> np.ndarray:
    """Ys: [T,N,S] objetivo escalado.  Devuelve y_hat [len(target_idx), N, S]."""
    preds = []
    train_mean = Ys[train_idx].mean(axis=0)
    for t in target_idx:
        if name == "persistence":
            preds.append(Ys[t - 1])
        elif name == "seasonal_naive":
            preds.append(Ys[t - 12] if t - 12 >= 0 else Ys[t - 1])
        elif name == "historical_mean":
            preds.append(train_mean)
        else:
            raise ValueError(f"baseline analitico desconocido: {name}")
    return np.stack(preds, axis=0)
