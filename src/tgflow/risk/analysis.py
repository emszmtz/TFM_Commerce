"""Orquestacion del analisis de riesgo: indices, escenarios y rankings."""
from __future__ import annotations

import numpy as np

from ..utils import get_logger
from . import cascade, fragility

_log = get_logger("tgflow.risk")


def _topk(values: np.ndarray, names: list[str], k: int = 10) -> list[tuple[str, float]]:
    order = np.argsort(values)[::-1][:k]
    return [(names[i], round(float(values[i]), 4)) for i in order]


def run_risk_analysis(cfg, panel) -> dict:
    """Analisis de riesgo completo sobre el panel. Devuelve indices + escenarios."""
    k = int(cfg.risk.topk_report)
    isos, sectors = panel.isos, panel.sectors

    exp = fragility.chokepoint_exposure(panel)
    conc = fragility.supplier_concentration(cfg, panel)
    cent = fragility.trade_centrality(panel)

    # --- exposicion a chokepoints: paises mas expuestos por cuello de botella --- #
    cps = exp["chokepoints"]
    exposure_by_cp = {}
    for ci, c in enumerate(cps):
        if c == "Cape of Good Hope":
            continue
        exposure_by_cp[c] = _topk(exp["country_exposure"][:, ci], isos, 8)

    # --- escenarios de disrupcion --- #
    scenarios_def = [
        ("Suez Canal", ["Suez Canal"]),
        ("Panama Canal", ["Panama Canal"]),
        ("Strait of Malacca", ["Strait of Malacca"]),
        ("Strait of Hormuz", ["Strait of Hormuz"]),
        ("Crisis Mar Rojo", ["Suez Canal", "Bab-el-Mandeb"]),
        ("Taiwan Strait", ["Taiwan Strait"]),
    ]
    scenarios = {}
    for name, cp_list in scenarios_def:
        r = cascade.chokepoint_scenario(cfg, panel, cp_list, severity=1.0)
        scenarios[name] = {
            "trade_at_risk_%": round(100 * r["trade_at_risk_frac"], 2),
            "amplificacion": round(r["amplification"], 2),
            "top_paises": _topk(r["country_risk"], isos, k),
            "top_sectores": _topk(r["sector_risk"], sectors, len(sectors)),
            "_country_risk": r["country_risk"], "_sector_risk": r["sector_risk"],
        }

    # --- escenarios de proveedor clave (semiconductores, manufactura) --- #
    for sup in ["CHN", "TWN"]:
        r = cascade.supplier_scenario(cfg, panel, sup, severity=1.0)
        scenarios[f"Caida proveedor {sup}"] = {
            "top_paises": _topk(r["country_risk"], isos, k),
            "top_sectores": _topk(r["sector_risk"], sectors, len(sectors)),
            "_country_risk": r["country_risk"], "_sector_risk": r["sector_risk"],
        }

    result = {
        "exposicion_chokepoints": {
            "por_chokepoint": exposure_by_cp,
            "paises_mas_dependientes_HHI": _topk(exp["country_hhi"], isos, k),
            "_country_exposure": exp["country_exposure"],
            "_sector_exposure": exp["sector_exposure"],
            "_country_hhi": exp["country_hhi"],
            "chokepoints": cps,
        },
        "fragilidad_proveedores": {
            "paises_mas_fragiles": _topk(conc["supplier_fragility"], isos, k),
            "_supplier_fragility": conc["supplier_fragility"],
            "_supplier_hhi_sector": conc["supplier_hhi_sector"],
        },
        "centralidad": {
            "eigenvector": _topk(cent["eigenvector"], isos, k),
            "betweenness": _topk(cent["betweenness"], isos, k),
            "_eigenvector": cent["eigenvector"],
            "_betweenness": cent["betweenness"],
            "_strength": cent["strength"],
        },
        "escenarios": scenarios,
        "isos": isos, "sectors": sectors,
    }
    _log.info("analisis de riesgo: %d escenarios, %d chokepoints, %d paises",
              len(scenarios), len(cps), len(isos))
    return result
