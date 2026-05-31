"""Modelo gravitatorio estructural del comercio, calibrado con macro REAL.

flujo_ij ~ (PIB_i^a * PIB_j^b / distancia_ij^g) * especializacion_i,s * demanda_j,s

Sobre la base gravitatoria se aplican: especializacion exportadora e importadora
por sector (priors economicos realistas), estacionalidad sectorial, tendencia
(implicita en el PIB anual real -> incluye la caida COVID-2020) y ruido AR(1)
idiosincratico. El resultado es un panel mensual denso y reproducible.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..utils import get_logger
from . import comtrade
from .geo import get_network
from .panel import TradePanel
from .worldbank import fetch_macro

_log = get_logger("tgflow.gravity")

# Comercio mundial de mercancias de referencia (~USD/anio) para fijar la escala
WORLD_ANNUAL_TRADE_USD = 2.3e13

# --- Priors de ESPECIALIZACION EXPORTADORA (multiplicadores; 1.0 = neutro) --- #
EXPORTER_PRIORS: dict[str, dict[str, float]] = {
    "energy_fuels":        {"SAU": 7, "ARE": 5, "QAT": 5, "IRN": 4, "RUS": 6, "NGA": 5, "USA": 2, "CAN": 2, "AUS": 2},
    "electronics_semicon": {"TWN": 8, "KOR": 6, "CHN": 5, "JPN": 3, "MYS": 3, "SGP": 3, "VNM": 3, "USA": 2, "DEU": 2},
    "automotive":          {"DEU": 6, "JPN": 5, "KOR": 4, "MEX": 4, "USA": 3, "ESP": 3, "CZE": 3, "THA": 2},
    "machinery":           {"DEU": 5, "CHN": 5, "JPN": 4, "ITA": 4, "USA": 4, "KOR": 2},
    "agri_food":           {"BRA": 5, "ARG": 4, "USA": 4, "AUS": 4, "NLD": 3, "IDN": 3, "THA": 3, "IND": 2},
    "pharma":              {"CHE": 7, "DEU": 5, "IRL": 7, "USA": 4, "BEL": 4, "IND": 3},
    "base_metals":         {"CHN": 5, "RUS": 4, "AUS": 4, "KOR": 3, "JPN": 3, "BRA": 3, "ZAF": 3, "IND": 2},
    "textiles_apparel":    {"CHN": 6, "VNM": 5, "IND": 4, "TUR": 4, "IDN": 3, "THA": 2},
    "chemicals":           {"DEU": 4, "USA": 4, "CHN": 4, "SAU": 3, "KOR": 3, "NLD": 3, "BEL": 3},
    "other_manuf":         {"CHN": 4, "ITA": 3, "DEU": 3, "USA": 2},
}

# --- Priors de PROPENSION IMPORTADORA (demanda por sector) ------------------ #
IMPORTER_PRIORS: dict[str, dict[str, float]] = {
    "energy_fuels":        {"CHN": 5, "JPN": 5, "KOR": 5, "IND": 4, "DEU": 3, "USA": 3, "NLD": 3, "SGP": 3},
    "electronics_semicon": {"CHN": 5, "USA": 5, "MEX": 3, "DEU": 3, "JPN": 3, "KOR": 3, "VNM": 3},
    "automotive":          {"USA": 6, "CHN": 4, "DEU": 4, "GBR": 4, "FRA": 3, "BEL": 3},
    "machinery":           {"USA": 5, "CHN": 5, "DEU": 3, "MEX": 3, "IND": 3},
    "agri_food":           {"CHN": 6, "JPN": 4, "USA": 3, "DEU": 3, "NLD": 3, "GBR": 3, "EGY": 3, "SAU": 2},
    "pharma":              {"USA": 6, "DEU": 4, "CHN": 4, "JPN": 3, "BEL": 3, "GBR": 3},
    "base_metals":         {"CHN": 4, "USA": 4, "DEU": 3, "JPN": 3, "KOR": 3},
    "textiles_apparel":    {"USA": 6, "DEU": 4, "JPN": 4, "GBR": 3, "FRA": 3},
    "chemicals":           {"CHN": 5, "USA": 4, "DEU": 3, "BRA": 3, "IND": 3},
    "other_manuf":         {"USA": 5, "DEU": 3, "GBR": 3, "FRA": 3, "JPN": 3},
}


def _months(cfg) -> list[str]:
    return (
        pd.date_range(f"{cfg.data.start}-01", f"{cfg.data.end}-01", freq=cfg.data.freq)
        .strftime("%Y-%m")
        .tolist()
    )


def _distance_matrix(isos: list[str]) -> np.ndarray:
    """Matriz NxN de distancias maritimas (km) entre puertos de paises."""
    net = get_network()
    n = len(isos)
    D = np.zeros((n, n), dtype=np.float64)
    for i, a in enumerate(isos):
        for j, b in enumerate(isos):
            if i != j:
                D[i, j] = max(net.route_distance_km(a, b), 500.0)
    return D


def _specialization(cfg, priors: dict, rng: np.random.Generator) -> np.ndarray:
    """Matriz [N, S] de multiplicadores: prior economico * heterogeneidad lognormal."""
    isos, sectors = cfg.data.countries, cfg.sector_names
    M = np.ones((len(isos), len(sectors)), dtype=np.float64)
    for s_idx, sector in enumerate(sectors):
        for iso, mult in priors.get(sector, {}).items():
            if iso in isos:
                M[isos.index(iso), s_idx] = mult
    # heterogeneidad idiosincratica suave (reproducible)
    M *= np.exp(rng.normal(0.0, 0.30, size=M.shape))
    return M


def build_panel(cfg) -> TradePanel:
    """Construye el panel comercial mensual denso [T, S, N, N]."""
    rng = np.random.default_rng(cfg.seed)
    months = _months(cfg)
    isos = list(cfg.data.countries)
    sectors = cfg.sector_names
    T, S, N = len(months), len(sectors), len(isos)
    g = cfg.data.gravity

    # --- macro real -> PIB[t, i] (PIB del anio del mes t, normalizado a 1e12) --- #
    macro = fetch_macro(cfg)
    gdp_lookup = {(r.iso, int(r.year)): r.gdp_usd for r in macro.itertuples()}
    years = [int(m[:4]) for m in months]
    gdp = np.array(
        [[gdp_lookup[(iso, y)] for iso in isos] for y in years], dtype=np.float64
    ) / 1e12  # [T, N]

    # --- termino gravitatorio grav[t, i, j] --- #
    D = _distance_matrix(isos)                                   # [N, N]
    Ga = gdp ** g.gdp_exp_origin                                 # [T, N]
    Gb = gdp ** g.gdp_exp_dest                                   # [T, N]
    dist_term = np.where(D > 0, D ** g.distance_decay, 1.0)      # [N, N]
    grav = (Ga[:, :, None] * Gb[:, None, :]) / dist_term[None]   # [T, N, N]
    for i in range(N):
        grav[:, i, i] = 0.0                                      # sin comercio consigo mismo

    # --- especializacion exportadora E[i,s] e importadora Md[j,s] --- #
    E = _specialization(cfg, EXPORTER_PRIORS, rng)               # [N, S]
    Md = _specialization(cfg, IMPORTER_PRIORS, rng)              # [N, S]
    ES = np.einsum("is,js->sij", E, Md)                          # [S, N, N]

    # --- estacionalidad sectorial season[t, s] --- #
    month_num = np.array([int(m[5:7]) - 1 for m in months])      # 0..11
    phase = rng.uniform(0, 12, size=S)
    amp = g.seasonality_amp * (0.5 + rng.uniform(0, 1.0, size=S))
    season = 1.0 + amp[None, :] * np.sin(
        2 * np.pi * (month_num[:, None] + phase[None, :]) / 12.0
    )                                                            # [T, S]

    # --- ruido AR(1) idiosincratico noise[t, s, i, j] --- #
    rho, sigma = 0.55, g.noise_sigma
    W = rng.standard_normal(size=(T, S, N, N)).astype(np.float64)
    eps = np.empty_like(W)
    eps[0] = sigma * W[0]
    k = np.sqrt(1.0 - rho**2)
    for t in range(1, T):
        eps[t] = rho * eps[t - 1] + k * sigma * W[t]
    noise = np.exp(eps - 0.5 * sigma**2)                         # lognormal ~insesgado

    # --- ensamblado [T, S, N, N] --- #
    flows = (
        grav[:, None, :, :]
        * ES[None, :, :, :]
        * season[:, :, None, None]
        * noise
    )

    # --- calibracion: cuotas sectoriales (Comtrade real si hay clave) y escala global --- #
    shares = comtrade.fetch_sector_shares(cfg) or {
        s: cfg.data.sectors[s].share for s in sectors
    }
    shares = np.array([shares.get(s, cfg.data.sectors[s].share) for s in sectors])
    shares = shares / shares.sum()
    target_total = WORLD_ANNUAL_TRADE_USD * (T / 12.0)
    sec_total = flows.sum(axis=(0, 2, 3))                        # [S]
    K = (shares * target_total) / np.maximum(sec_total, 1e-9)    # [S]
    flows *= K[None, :, None, None]

    panel = TradePanel(
        months=months, sectors=sectors, isos=isos,
        flows=flows.astype(np.float32), source="gravity",
        meta={"calibrated_with": "worldbank+comtrade" if comtrade.is_available(cfg)
              else "worldbank", "world_annual_trade_usd": WORLD_ANNUAL_TRADE_USD},
    )
    _log.info(
        "panel gravitatorio: T=%d S=%d N=%d | comercio mundial medio=%.2f T USD/mes",
        T, S, N, panel.world_trade().mean() / 1e12,
    )
    return panel
