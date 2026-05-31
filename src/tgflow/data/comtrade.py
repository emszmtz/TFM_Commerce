"""Cliente de UN Comtrade (API v1).

El *free tier* de Comtrade exige una `subscription-key` (variable de entorno
COMTRADE_KEY) y limita fuertemente el volumen de consultas. Por eso el panel
denso mensual pais x pais x sector lo genera el modelo gravitatorio calibrado
con macro REAL del Banco Mundial (ver gravity.py) -- enfoque estandar en
economia internacional (modelo gravitatorio estructural del comercio).

Si hay clave disponible, este cliente:
  * descarga flujos reales reporter<->partner (anuales/mensuales) con cache, y
  * deriva cuotas sectoriales reales para *calibrar* el gravitatorio.
Si no hay clave, `is_available()` devuelve False y el pipeline usa la
configuracion por defecto. Asi el sistema es "hibrido": real cuando se puede,
reproducible siempre.
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from ..utils import get_logger, load_json, save_json
from .http import get_json

_log = get_logger("tgflow.comtrade")

# Secciones HS -> sector agregado del proyecto (para calibrar cuotas reales)
_HS2_TO_SECTOR: dict[range, str] = {
    range(1, 25): "agri_food",
    range(27, 28): "energy_fuels",
    range(28, 39): "chemicals",      # pharma (30) se reclasifica abajo
    range(50, 64): "textiles_apparel",
    range(72, 84): "base_metals",
    range(84, 85): "machinery",
    range(85, 86): "electronics_semicon",
    range(87, 88): "automotive",
}


def _key(cfg) -> str | None:
    return os.environ.get(cfg.data.comtrade.subscription_key_env)


def is_available(cfg) -> bool:
    """True si Comtrade esta habilitado y hay clave de suscripcion."""
    return bool(cfg.data.comtrade.enabled and _key(cfg))


def _hs2_to_sector(hs2: int) -> str | None:
    if hs2 == 30:
        return "pharma"
    for rng, sector in _HS2_TO_SECTOR.items():
        if hs2 in rng:
            return sector
    return "other_manuf"


def fetch_trade(
    cfg,
    reporter: str,
    period: str,
    flow: str = "X",
    partner: str = "0",
    cmd: str = "TOTAL",
    freq: str = "A",
) -> pd.DataFrame | None:
    """Descarga (con cache) un corte de Comtrade. None si no hay clave o falla.

    reporter/partner: codigos numericos M49 (p.ej. '842'=USA) o ISO3 admitido.
    flow: 'X'=exportaciones, 'M'=importaciones. cmd: codigo HS o 'TOTAL'.
    """
    if not is_available(cfg):
        return None
    cache_dir = Path(cfg.paths.data_raw) / "comtrade"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{reporter}_{partner}_{flow}_{cmd}_{freq}_{period}.json"
    if cache_file.exists():
        return pd.DataFrame(load_json(cache_file))

    url = f"{cfg.data.comtrade.base_url}/C/{freq}/HS"
    params = {
        "reporterCode": reporter,
        "partnerCode": partner,
        "period": period,
        "cmdCode": cmd,
        "flowCode": flow,
    }
    headers = {"Ocp-Apim-Subscription-Key": _key(cfg)}
    payload = get_json(
        url, params=params, headers=headers,
        timeout=cfg.data.comtrade.timeout, retries=cfg.data.comtrade.max_retries,
    )
    if not payload or "data" not in payload:
        _log.warning("Comtrade sin datos para %s/%s/%s", reporter, period, flow)
        return None
    df = pd.DataFrame(payload["data"])
    save_json(df.to_dict("records"), cache_file)
    return df


def fetch_sector_shares(cfg, period: str | None = None) -> dict[str, float] | None:
    """Cuotas sectoriales reales del comercio mundial (calibracion del gravitatorio).

    Devuelve {sector: share} normalizado a 1, o None si Comtrade no esta disponible.
    """
    if not is_available(cfg):
        _log.info("Comtrade no disponible (sin %s); se usan cuotas del config",
                  cfg.data.comtrade.subscription_key_env)
        return None
    period = period or str(cfg.data.end)[:4]
    # exportaciones mundiales por capitulo HS2 (reporter='all', partner='World')
    df = fetch_trade(cfg, reporter="all", period=period, flow="X",
                     partner="0", cmd="AG2", freq="A")
    if df is None or df.empty:
        return None
    col_val = "primaryValue" if "primaryValue" in df.columns else "TradeValue"
    df["hs2"] = pd.to_numeric(df.get("cmdCode"), errors="coerce")
    df["sector"] = df["hs2"].dropna().astype(int).map(_hs2_to_sector)
    agg = df.groupby("sector")[col_val].sum()
    agg = agg[agg.index.isin(cfg.sector_names)]
    if agg.empty:
        return None
    shares = (agg / agg.sum()).to_dict()
    _log.info("cuotas sectoriales REALES de Comtrade (%s): %s", period,
              {k: round(v, 3) for k, v in shares.items()})
    return shares
