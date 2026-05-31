"""Capas de convolucion de grafo densas (operan con adyacencia normalizada).

Trabajamos con adyacencia densa porque N es pequeno (~37 nodos): evita la
dependencia de torch-scatter/torch-sparse y mantiene el codigo autocontenido.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class DenseGCNLayer(nn.Module):
    r"""Convolucion de grafo densa multi-salto (estilo Chebyshev/GCN).

    Calcula  H = \sum_{k=0}^{K} (\hat{A}^k X) W_k ,  con \hat{A} la adyacencia
    normalizada. K=0 es una capa lineal por nodo; K>=1 agrega informacion de
    los vecinos hasta K saltos.
    """

    def __init__(self, in_dim: int, out_dim: int, k_hops: int = 2, bias: bool = True):
        super().__init__()
        self.k_hops = k_hops
        self.linears = nn.ModuleList(
            [nn.Linear(in_dim, out_dim, bias=(bias and k == 0)) for k in range(k_hops + 1)]
        )

    def forward(self, x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        # x: [B, N, in]   A: [B, N, N]
        out = self.linears[0](x)
        xk = x
        for k in range(1, self.k_hops + 1):
            xk = torch.bmm(A, xk)            # propaga un salto mas
            out = out + self.linears[k](xk)
        return out


class GConvGRUCell(nn.Module):
    """Celda GRU con convolucion de grafo (Seo et al., 2018; base del TGCN).

    Sustituye las transformaciones lineales de la GRU por convoluciones de grafo,
    de modo que las puertas integran la estructura espacial en cada paso temporal.
    """

    def __init__(self, in_dim: int, hidden: int, k_hops: int = 2):
        super().__init__()
        self.hidden = hidden
        d = in_dim + hidden
        self.conv_z = DenseGCNLayer(d, hidden, k_hops)   # puerta de actualizacion
        self.conv_r = DenseGCNLayer(d, hidden, k_hops)   # puerta de reinicio
        self.conv_h = DenseGCNLayer(d, hidden, k_hops)   # estado candidato

    def forward(self, x: torch.Tensor, h: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        # x: [B,N,in]  h: [B,N,hidden]  A: [B,N,N]
        xh = torch.cat([x, h], dim=-1)
        z = torch.sigmoid(self.conv_z(xh, A))
        r = torch.sigmoid(self.conv_r(xh, A))
        xrh = torch.cat([x, r * h], dim=-1)
        n = torch.tanh(self.conv_h(xrh, A))
        return (1.0 - z) * h + z * n
