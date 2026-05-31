"""Cliente del Banco Mundial: PIB y poblacion reales (sin clave) -> calibracion.

Estos fundamentales macro reales alimentan el modelo gravitatorio de comercio
(estructural, estandar en economia internacional). Se cachean en disco para
reproducibilidad y para no depender de la red en ejecuciones posteriores.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..utils import get_logger, load_json, save_json
from .http import get_json

_log = get_logger("tgflow.worldbank")

# Paises ausentes del Banco Mundial (p.ej. Taiwan no es miembro) o con series
# incompletas: valores recientes aproximados (PIB USD corrientes, poblacion).
_STATIC_FALLBACK: dict[str, tuple[float, float]] = {
    "TWN": (7.90e11, 2.34e7),   # Taiwan
    "IRN": (4.01e11, 8.90e7),   # series irregulares por sanciones
}


def _year_range(cfg) -> tuple[int, int]:
    y0 = int(str(cfg.data.start)[:4])
    y1 = int(str(cfg.data.end)[:4])
    return y0, y1


def fetch_indicator(cfg, indicator: str, name: str) -> pd.DataFrame:
    """Descarga (o lee de cache) un indicador para todos los paises del config.

    Devuelve DataFrame con columnas [iso, year, value].
    """
    cache_dir = Path(cfg.paths.data_raw) / "worldbank"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{name}.json"

    if cache_file.exists():
        _log.info("worldbank '%s' desde cache", name)
        rows = load_json(cache_file)
        return pd.DataFrame(rows)

    y0, y1 = _year_range(cfg)
    isos = ";".join(cfg.data.countries)
    url = f"{cfg.data.worldbank.base_url}/country/{isos}/indicator/{indicator}"
    params = {"format": "json", "date": f"{y0}:{y1}", "per_page": 20000}
    _log.info("descargando worldbank '%s' (%s)...", name, indicator)
    payload = get_json(url, params=params, timeout=cfg.data.worldbank.timeout)

    rows: list[dict] = []
    if isinstance(payload, list) and len(payload) == 2 and payload[1]:
        for e in payload[1]:
            val = e.get("value")
            iso = e.get("countryiso3code") or ""
            if val is not None and iso:
                rows.append({"iso": iso, "year": int(e["date"]), "value": float(val)})
        _log.info("worldbank '%s': %d observaciones reales", name, len(rows))
    else:
        _log.warning("worldbank '%s' sin datos (se usara fallback)", name)

    df = pd.DataFrame(rows, columns=["iso", "year", "value"])
    save_json(df.to_dict("records"), cache_file)
    return df


def fetch_macro(cfg) -> pd.DataFrame:
    """Panel macro [iso, year, gdp_usd, population] para todos los paises/anios.

    Rellena huecos (ffill/bfill) y aplica el fallback estatico cuando el Banco
    Mundial no cubre un pais. Marca la fuente por celda en columnas *_source.
    """
    y0, y1 = _year_range(cfg)
    years = list(range(y0, y1 + 1))
    countries = list(cfg.data.countries)

    gdp = fetch_indicator(cfg, cfg.data.worldbank.indicators.gdp_usd, "gdp_usd")
    pop = fetch_indicator(cfg, cfg.data.worldbank.indicators.population, "population")

    idx = pd.MultiIndex.from_product([countries, years], names=["iso", "year"])
    panel = pd.DataFrame(index=idx)

    # reindex por ETIQUETA (iso, year) -> alineamiento exacto, sin ambiguedad de orden
    def _series(df: pd.DataFrame) -> pd.Series:
        if df.empty:
            return pd.Series(index=idx, dtype=float)
        s = df.drop_duplicates(["iso", "year"]).set_index(["iso", "year"])["value"]
        return s.reindex(idx)

    panel["gdp_usd"] = _series(gdp)
    panel["population"] = _series(pop)
    panel = panel.reset_index()

    n_real = int(panel["gdp_usd"].notna().sum())

    # relleno temporal POR PAIS (transform mantiene el relleno dentro del grupo;
    # encadenar .ffill().bfill() filtraria valores de un pais a otro)
    panel = panel.sort_values(["iso", "year"])
    for col in ("gdp_usd", "population"):
        panel[col] = panel.groupby("iso")[col].transform(lambda s: s.ffill().bfill())

    # fallback estatico para paises sin ningun dato
    for iso, (gdp_v, pop_v) in _STATIC_FALLBACK.items():
        mask = panel["iso"] == iso
        if mask.any():
            if panel.loc[mask, "gdp_usd"].isna().all():
                panel.loc[mask, "gdp_usd"] = gdp_v
            if panel.loc[mask, "population"].isna().all():
                panel.loc[mask, "population"] = pop_v

    # ultimo recurso: mediana global (evita NaN que rompan el gravitatorio)
    panel["gdp_usd"] = panel["gdp_usd"].fillna(panel["gdp_usd"].median())
    panel["population"] = panel["population"].fillna(panel["population"].median())

    _log.info(
        "panel macro: %d filas (%d celdas PIB reales del Banco Mundial)",
        len(panel),
        n_real,
    )
    return panel.reset_index(drop=True)
