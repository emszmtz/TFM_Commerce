"""Propagacion de disrupciones (cascada) sobre el grafo de comercio.

Modelo de difusion tipo input-output simplificado: un shock reduce los flujos
de las rutas afectadas; la escasez de inputs importados se propaga a los paises
dependientes (mas si el sector es poco sustituible), que a su vez disminuyen sus
exportaciones -> cascada amortiguada. Produce el riesgo de disrupcion por pais y
por sector ante escenarios (cierre de chokepoint, caida de un proveedor clave).
"""
from __future__ import annotations

import numpy as np

from ..data.geo import chokepoint_names, get_network
from .fragility import reference_snapshot, route_membership


def build_reliance(cfg, panel, months_back: int = 12) -> np.ndarray:
    """Matriz de dependencia critica w[j, i]: cuanto depende j de su proveedor i.

    Ponderada por la rigidez (1-sustituibilidad) del sector. Cada fila suma 1.
    """
    Fbar = reference_snapshot(panel, months_back)          # [S, I, J]
    sub = np.array([cfg.data.sectors[s].substitutability for s in panel.sectors])
    crit = (1.0 - sub)[:, None, None]
    weighted = (Fbar * crit).sum(axis=0)                   # [I, J] import critico i->j
    w = weighted.T                                         # [J, I]
    w = w / (w.sum(axis=1, keepdims=True) + 1e-12)
    return w


def cascade(d0: np.ndarray, w: np.ndarray, steps: int, damping: float) -> np.ndarray:
    """Itera la propagacion: d <- clip(d0 + damping * (w @ d), 0, 1)."""
    d = d0.copy()
    for _ in range(steps):
        d = np.clip(d0 + damping * (w @ d), 0.0, 1.0)
    return d


def chokepoint_scenario(cfg, panel, chokepoints: list[str], severity: float = 1.0,
                        months_back: int = 12) -> dict:
    """Disrupcion por cierre de uno o varios chokepoints. Devuelve riesgo pais/sector."""
    Fbar = reference_snapshot(panel, months_back)          # [S, I, J]
    isos, sectors = panel.isos, panel.sectors
    cps = chokepoint_names()
    member = route_membership(isos)                        # [I, J, C]
    sel = np.array([1.0 if c in chokepoints else 0.0 for c in cps])
    route_hit = (member @ sel) > 0                         # [I, J] ruta afectada

    sub = np.array([cfg.data.sectors[s].substitutability for s in sectors])
    crit = (1.0 - sub)[:, None, None]

    # disrupcion directa de las importaciones de j (escasez de inputs criticos)
    imp_crit = (Fbar * crit)                               # [S, I, J]
    disrupted = (imp_crit * route_hit[None]).sum(axis=(0, 1)) * severity   # [J]
    total_crit = imp_crit.sum(axis=(0, 1)) + 1e-9          # [J]
    d0 = np.clip(disrupted / total_crit, 0.0, 1.0)         # [J]

    w = build_reliance(cfg, panel, months_back)
    d = cascade(d0, w, cfg.risk.cascade_steps, cfg.risk.cascade_damping)

    # riesgo sectorial: ponderado por la cuota de exportacion de cada pais en el sector
    exp_by_country_sector = Fbar.sum(axis=2).T             # [J, S] export de j por sector
    sector_share = exp_by_country_sector / (exp_by_country_sector.sum(axis=0) + 1e-9)
    sector_risk = (sector_share * d[:, None]).sum(axis=0)  # [S]

    bidir = Fbar.sum(axis=0)
    country_trade = bidir.sum(axis=1) + bidir.sum(axis=0)
    trade_at_risk = float((d * country_trade).sum() / country_trade.sum())

    return {
        "scenario": "+".join(chokepoints), "severity": severity,
        "country_risk": d, "country_risk_direct": d0, "sector_risk": sector_risk,
        "trade_at_risk_frac": trade_at_risk, "isos": isos, "sectors": sectors,
        "amplification": float(d.sum() / max(d0.sum(), 1e-9)),
    }


def supplier_scenario(cfg, panel, supplier_iso: str, severity: float = 1.0,
                      months_back: int = 12) -> dict:
    """Disrupcion por caida de un proveedor clave (p.ej. CHN). Riesgo pais/sector."""
    Fbar = reference_snapshot(panel, months_back)          # [S, I, J]
    isos, sectors = panel.isos, panel.sectors
    si = isos.index(supplier_iso)
    sub = np.array([cfg.data.sectors[s].substitutability for s in sectors])
    crit = (1.0 - sub)[:, None, None]
    imp_crit = Fbar * crit                                 # [S, I, J]

    # disrupcion directa de j = cuota de importaciones criticas de j que venian de si
    from_supplier = imp_crit[:, si, :].sum(axis=0)         # [J]
    total_crit = imp_crit.sum(axis=(0, 1)) + 1e-9          # [J]
    d0 = np.clip(from_supplier / total_crit * severity, 0.0, 1.0)
    d0[si] = max(d0[si], severity)                         # el propio proveedor cae

    w = build_reliance(cfg, panel, months_back)
    d = cascade(d0, w, cfg.risk.cascade_steps, cfg.risk.cascade_damping)

    exp_cs = Fbar.sum(axis=2).T
    sector_share = exp_cs / (exp_cs.sum(axis=0) + 1e-9)
    sector_risk = (sector_share * d[:, None]).sum(axis=0)
    return {"scenario": f"caida_{supplier_iso}", "severity": severity,
            "country_risk": d, "country_risk_direct": d0, "sector_risk": sector_risk,
            "isos": isos, "sectors": sectors}
