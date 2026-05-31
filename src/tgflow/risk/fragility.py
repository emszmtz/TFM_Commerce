"""Fragilidad logistica: exposicion a chokepoints, concentracion y centralidad.

Trabaja sobre un *snapshot* estructural (media de los ultimos meses del panel).
Indices clave (todos interpretables economicamente):
  * exposicion a chokepoints por pais/sector y su concentracion (HHI).
  * concentracion de proveedores por pais/sector (HHI de origen de importaciones).
  * centralidad del pais en el grafo de comercio (importancia sistemica).
"""
from __future__ import annotations

import networkx as nx
import numpy as np

from ..data.geo import chokepoint_names, get_network


def reference_snapshot(panel, months_back: int = 12) -> np.ndarray:
    """Flujo medio por sector de los ultimos `months_back` meses. [S, N, N]."""
    return panel.flows[-months_back:].mean(axis=0)         # [S, N, N]


def route_membership(isos: list[str]) -> np.ndarray:
    """Matriz [N, N, C]: 1 si la ruta i->j atraviesa el chokepoint c."""
    net = get_network()
    cps = chokepoint_names()
    cp_idx = {c: k for k, c in enumerate(cps)}
    N, C = len(isos), len(cps)
    M = np.zeros((N, N, C), dtype=np.float32)
    for i, a in enumerate(isos):
        for j, b in enumerate(isos):
            if i != j:
                for c in net.route_chokepoints(a, b):
                    M[i, j, cp_idx[c]] = 1.0
    return M


def _hhi(shares: np.ndarray, axis: int = -1) -> np.ndarray:
    """Indice Herfindahl-Hirschman: suma de cuadrados de cuotas normalizadas."""
    tot = shares.sum(axis=axis, keepdims=True)
    p = shares / np.maximum(tot, 1e-12)
    return (p**2).sum(axis=axis)


def chokepoint_exposure(panel, months_back: int = 12) -> dict:
    """Exposicion a chokepoints por pais y por sector (+ HHI de dependencia)."""
    Fbar = reference_snapshot(panel, months_back)          # [S, N, N]
    isos, sectors, cps = panel.isos, panel.sectors, chokepoint_names()
    member = route_membership(isos)                        # [N, N, C]

    bilat = Fbar.sum(axis=0)                                # [N, N] comercio total i->j
    bidir = bilat + bilat.T                                 # comercio bidireccional

    # pais x chokepoint: comercio del pais que pasa por c / comercio total del pais
    trade_through = np.einsum("ij,ijc->ic", bidir, member)  # [N, C]
    country_total = bidir.sum(axis=1, keepdims=True) + 1e-9
    country_exp = trade_through / country_total             # [N, C]

    # sector x chokepoint (global): comercio del sector por c / comercio del sector
    sec_through = np.einsum("sij,ijc->sc", Fbar + Fbar.transpose(0, 2, 1), member)
    sec_total = (Fbar.sum(axis=(1, 2)) * 2)[:, None] + 1e-9
    sector_exp = sec_through / sec_total                    # [S, C]

    return {
        "chokepoints": cps,
        "country_exposure": country_exp,                    # [N, C]
        "sector_exposure": sector_exp,                      # [S, C]
        "country_hhi": _hhi(country_exp),                   # [N] concentracion de chokepoints
        "country_total_exposure": country_exp.sum(axis=1),  # [N] suma de exposiciones
        "isos": isos, "sectors": sectors,
    }


def supplier_concentration(cfg, panel, months_back: int = 12) -> dict:
    """Concentracion de proveedores (HHI de origen de importaciones) por pais/sector."""
    Fbar = reference_snapshot(panel, months_back)          # [S, N, N]  (i->j)
    isos, sectors = panel.isos, panel.sectors
    sub = np.array([cfg.data.sectors[s].substitutability for s in sectors])  # [S]

    # importaciones de j en sector s desde i: Fbar[s, i, j]
    imp = Fbar.transpose(0, 2, 1)                           # [S, J, I] = imports de j desde i
    hhi_js = _hhi(imp, axis=2)                              # [S, J] concentracion proveedores

    # fragilidad de proveedores del pais j: HHI ponderado por volumen y rigidez sectorial
    imp_vol = imp.sum(axis=2)                               # [S, J] importaciones por sector
    crit = (1.0 - sub)[:, None]                             # rigidez (1-sustituibilidad)
    w = imp_vol * crit                                      # peso critico
    frag = (hhi_js * w).sum(axis=0) / (w.sum(axis=0) + 1e-9)  # [J]

    return {
        "supplier_hhi_sector": hhi_js,                      # [S, N]
        "supplier_fragility": frag,                         # [N]
        "isos": isos, "sectors": sectors,
    }


def trade_centrality(panel, months_back: int = 12) -> dict:
    """Centralidad de los paises en el grafo de comercio (importancia sistemica)."""
    Fbar = reference_snapshot(panel, months_back).sum(axis=0)   # [N, N]
    isos = panel.isos
    G = nx.DiGraph()
    G.add_nodes_from(range(len(isos)))
    thr = np.quantile(Fbar[Fbar > 0], 0.5)                 # poda aristas debiles
    for i in range(len(isos)):
        for j in range(len(isos)):
            if i != j and Fbar[i, j] >= thr:
                G.add_edge(i, j, weight=float(Fbar[i, j]),
                           distance=1.0 / float(Fbar[i, j]))
    try:
        eig = nx.eigenvector_centrality_numpy(G, weight="weight")
    except Exception:
        eig = {i: 0.0 for i in G}
    btw = nx.betweenness_centrality(G, weight="distance", normalized=True)
    strength = Fbar.sum(axis=1) + Fbar.sum(axis=0)
    return {
        "isos": isos,
        "eigenvector": np.array([eig.get(i, 0.0) for i in range(len(isos))]),
        "betweenness": np.array([btw.get(i, 0.0) for i in range(len(isos))]),
        "strength": strength / strength.sum(),
    }
