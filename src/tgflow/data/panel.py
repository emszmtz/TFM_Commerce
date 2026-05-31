"""Estructura central del panel comercial: tensor temporal pais x pais x sector.

flows[t, s, i, j] = valor (USD) exportado por el pais i al pais j en el sector s
durante el mes t. Es el objeto de datos sobre el que operan el simulador, el
acoplamiento con shocks maritimos, el grafo temporal y el analisis de riesgo.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class TradePanel:
    months: list[str]              # T etiquetas "YYYY-MM"
    sectors: list[str]             # S sectores
    isos: list[str]                # N paises (ISO3)
    flows: np.ndarray              # [T, S, N, N] float32  (exportador i -> importador j)
    source: str = "gravity"        # procedencia: gravity | comtrade | hybrid
    meta: dict = field(default_factory=dict)

    # -- dimensiones ------------------------------------------------------- #
    @property
    def T(self) -> int:
        return len(self.months)

    @property
    def S(self) -> int:
        return len(self.sectors)

    @property
    def N(self) -> int:
        return len(self.isos)

    def __post_init__(self):
        exp = (self.T, self.S, self.N, self.N)
        if self.flows.shape != exp:
            raise ValueError(f"flows {self.flows.shape} != esperado {exp}")
        self.flows = self.flows.astype(np.float32, copy=False)

    # -- indices ----------------------------------------------------------- #
    def iso_idx(self, iso: str) -> int:
        return self.isos.index(iso)

    def sector_idx(self, sector: str) -> int:
        return self.sectors.index(sector)

    def month_idx(self, month: str) -> int:
        return self.months.index(month)

    # -- agregados utiles -------------------------------------------------- #
    def total_flow(self, t: int | None = None) -> np.ndarray:
        """Flujo agregado sobre sectores. [N,N] si t dado, si no [T,N,N]."""
        return self.flows[t].sum(axis=0) if t is not None else self.flows.sum(axis=1)

    def exports_by_sector(self) -> np.ndarray:
        """Exportaciones totales por pais y sector. [T, N, S]."""
        return self.flows.sum(axis=3).transpose(0, 2, 1)

    def imports_by_sector(self) -> np.ndarray:
        """Importaciones totales por pais y sector. [T, N, S]."""
        return self.flows.sum(axis=2).transpose(0, 2, 1)

    def world_trade(self) -> np.ndarray:
        """Comercio mundial total por mes. [T]."""
        return self.flows.sum(axis=(1, 2, 3))

    # -- persistencia ------------------------------------------------------ #
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            flows=self.flows,
            months=np.array(self.months),
            sectors=np.array(self.sectors),
            isos=np.array(self.isos),
            source=np.array(self.source),
        )

    @classmethod
    def load(cls, path: str | Path) -> "TradePanel":
        d = np.load(Path(path), allow_pickle=True)
        return cls(
            months=list(d["months"]),
            sectors=list(d["sectors"]),
            isos=list(d["isos"]),
            flows=d["flows"],
            source=str(d["source"]),
        )
