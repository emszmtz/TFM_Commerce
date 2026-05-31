"""Temporal Graph Neural Network (TGCN / GConvGRU) implementado desde cero.

Procesa una ventana de W snapshots del grafo: en cada paso aplica una GRU con
convolucion de grafo (estructura espacial) y propaga el estado oculto en el
tiempo (dinamica temporal). La cabeza lineal predice las exportaciones por
sector del mes siguiente para cada nodo.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .layers import DenseGCNLayer, GConvGRUCell


class TGCN(nn.Module):
    """GConvGRU + cabeza de regresion por nodo.  forward -> [B, N, S]."""

    def __init__(self, in_dim: int, hidden: int, out_dim: int,
                 k_hops: int = 2, n_layers: int = 1, dropout: float = 0.2):
        super().__init__()
        self.hidden = hidden
        self.cells = nn.ModuleList(
            [GConvGRUCell(in_dim if i == 0 else hidden, hidden, k_hops)
             for i in range(n_layers)]
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, X: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        # X: [B, W, N, F]   A: [B, W, N, N]
        B, W, N, _ = X.shape
        hs = [X.new_zeros(B, N, self.hidden) for _ in self.cells]
        for w in range(W):
            inp = X[:, w]
            a = A[:, w]
            for li, cell in enumerate(self.cells):
                hs[li] = cell(inp, hs[li], a)
                inp = hs[li]
        h = self.dropout(hs[-1])
        return self.head(h)
