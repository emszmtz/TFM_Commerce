"""Simulador AIS / maritimo: transitos por chokepoint con shocks etiquetados.

A partir del panel comercial enrutado por la red maritima:
  1. Asigna a cada chokepoint la demanda de transitos (vessels-equivalentes)
     proporcional al comercio cuya ruta dominante lo atraviesa.
  2. Calibra la escala para una utilizacion base realista (~0.55).
  3. Inyecta los shocks del config: reduce la capacidad del chokepoint y
     reenruta una fraccion del trafico (p.ej. Asia-Europa por el Cabo cuando
     se cierra el Mar Rojo). El trafico no reenrutado se acumula -> congestion.
  4. Produce series semanales de transitos, utilizacion, estres y ETIQUETAS
     ground-truth de anomalia (ventanas de shock) para evaluar la deteccion.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..utils import get_logger
from .geo import CHOKEPOINTS, chokepoint_names, get_network
from .panel import TradePanel

_log = get_logger("tgflow.ais")

WEEKS_PER_MONTH = 4.345
REROUTE_CAP_THRESHOLD = 0.40  # solo cierres SEVEROS reenrutan; el resto hace cola

# Utilizacion base objetivo POR chokepoint (calibracion). Los grandes cuellos de
# botella operan cerca de capacidad en la realidad -> shocks producen caidas de
# transito detectables. El Cabo es alternativa no restringida (baja utilizacion).
TARGET_UTIL: dict[str, float] = {
    "Suez Canal": 0.85,
    "Panama Canal": 0.85,
    "Strait of Malacca": 0.82,
    "Bab-el-Mandeb": 0.80,
    "Strait of Hormuz": 0.80,
    "Bosphorus": 0.70,
    "Strait of Gibraltar": 0.60,
    "Taiwan Strait": 0.60,
    "English Channel": 0.55,
    "Danish Straits": 0.55,
    "Cape of Good Hope": 0.06,
}
DEFAULT_TARGET_UTIL = 0.55


@dataclass
class MaritimeData:
    weeks: list[str]               # W etiquetas de fecha (lunes de cada semana)
    chokepoints: list[str]         # C chokepoints
    months: list[str]              # T meses del panel (para agregacion)
    transits: np.ndarray           # [W, C] transitos semanales realizados
    capacity: np.ndarray           # [W, C] capacidad semanal (con shock)
    utilization: np.ndarray        # [W, C] demanda / capacidad
    stress: np.ndarray             # [W, C] estres logistico en [0,1]
    labels: np.ndarray             # [W, C] anomalia ground-truth {0,1}
    events: list[dict] = field(default_factory=list)

    @property
    def W(self) -> int:
        return len(self.weeks)

    @property
    def C(self) -> int:
        return len(self.chokepoints)

    def cp_idx(self, name: str) -> int:
        return self.chokepoints.index(name)

    def monthly_stress(self) -> np.ndarray:
        """Agrega el estres semanal a mensual (maximo del mes). [T, C]."""
        return self._monthly_agg(self.stress)

    def monthly_labels(self) -> np.ndarray:
        """Etiqueta ground-truth mensual: 1 si hubo shock en el chokepoint. [T, C]."""
        return (self._monthly_agg(self.labels.astype(np.float32)) > 0).astype(np.int8)

    def _monthly_agg(self, arr: np.ndarray) -> np.ndarray:
        wk_month = pd.to_datetime(self.weeks).strftime("%Y-%m")
        out = np.zeros((len(self.months), self.C), dtype=np.float32)
        for ti, m in enumerate(self.months):
            mask = wk_month == m
            if mask.any():
                out[ti] = arr[mask].max(axis=0)
        return out

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            weeks=np.array(self.weeks), chokepoints=np.array(self.chokepoints),
            months=np.array(self.months), transits=self.transits,
            capacity=self.capacity, utilization=self.utilization,
            stress=self.stress, labels=self.labels,
            events=np.array(self.events, dtype=object),
        )

    @classmethod
    def load(cls, path: str | Path) -> "MaritimeData":
        d = np.load(Path(path), allow_pickle=True)
        return cls(
            weeks=list(d["weeks"]), chokepoints=list(d["chokepoints"]),
            months=list(d["months"]), transits=d["transits"], capacity=d["capacity"],
            utilization=d["utilization"], stress=d["stress"], labels=d["labels"],
            events=list(d["events"]),
        )


def _stress_from_util(u: np.ndarray) -> np.ndarray:
    """Estres logistico [0,1]: congestion creciente >0.7, saturada por demanda no atendida."""
    unmet = np.clip(1.0 - 1.0 / np.maximum(u, 1e-6), 0.0, 1.0)   # fraccion no atendida (u>1)
    mild = np.clip((u - 0.7) / 0.3, 0.0, 1.0) * 0.5             # congestion 0.7<u<1
    return np.maximum(unmet, mild)


def simulate(cfg, panel: TradePanel) -> MaritimeData:
    rng = np.random.default_rng(cfg.seed + 1)
    net = get_network()
    cps = chokepoint_names()
    C = len(cps)
    cp_index = {c: k for k, c in enumerate(cps)}
    nominal_weekly = np.array([CHOKEPOINTS[c].capacity * 7.0 for c in cps])

    # --- semanas y mapeo a mes del panel --- #
    weeks_dt = pd.date_range(f"{panel.months[0]}-01", f"{panel.months[-1]}-28",
                             freq="W-MON")
    weeks = weeks_dt.strftime("%Y-%m-%d").tolist()
    W = len(weeks)
    wk_month_str = weeks_dt.strftime("%Y-%m")
    month_of_week = np.array(
        [panel.months.index(m) if m in panel.months else panel.T - 1
         for m in wk_month_str]
    )

    # --- comercio total por par y mes, y rutas base --- #
    total = panel.total_flow()                                  # [T, N, N]
    isos = panel.isos
    base_route: dict[tuple[int, int], list[str]] = {}
    for i, a in enumerate(isos):
        for j, b in enumerate(isos):
            if i != j:
                base_route[(i, j)] = net.route_chokepoints(a, b)

    tpu = float(cfg.sim.transit_per_usd)
    # demanda base por chokepoint y mes (sin shocks): [T, C]
    base_month = np.zeros((panel.T, C))
    for (i, j), route in base_route.items():
        if not route:
            continue
        load = total[:, i, j] * tpu / WEEKS_PER_MONTH            # [T]
        for c in route:
            base_month[:, cp_index[c]] += load

    tpu_eff = tpu  # la calibracion es POR chokepoint (mas abajo), no global

    # --- capacidad y etiquetas por shock --- #
    cap_mult = np.ones((W, C))
    labels = np.zeros((W, C), dtype=np.int8)
    events = []
    for sh in cfg.sim.shocks:
        c = sh.chokepoint
        if c not in cp_index:
            _log.warning("shock '%s' sobre chokepoint desconocido '%s'", sh.name, c)
            continue
        ci = cp_index[c]
        in_win = (weeks_dt >= pd.Timestamp(sh.start)) & (weeks_dt <= pd.Timestamp(sh.end))
        cap_mult[in_win, ci] = np.minimum(cap_mult[in_win, ci], float(sh.capacity_mult))
        labels[in_win, ci] = 1
        events.append({
            "name": sh.name, "chokepoint": c, "start": sh.start, "end": sh.end,
            "capacity_mult": float(sh.capacity_mult), "severity": sh.get("severity", ""),
            "weeks": int(in_win.sum()),
        })

    # --- demanda semanal con reenrutamiento en ventanas de shock --- #
    demand = base_month[month_of_week].copy()                   # [W, C] (sin shock)
    reroute_frac = float(cfg.sim.reroute_fraction)
    alt_cache: dict[tuple[int, int, frozenset], list[str]] = {}

    for w in range(W):
        blocked = frozenset(c for k, c in enumerate(cps) if cap_mult[w, k] <= REROUTE_CAP_THRESHOLD)
        if not blocked:
            continue
        t = month_of_week[w]
        # recomputar demanda de la semana repartiendo reroutes
        demand[w] = 0.0
        for (i, j), route in base_route.items():
            if not route:
                continue
            load = total[t, i, j] * tpu_eff / WEEKS_PER_MONTH
            if blocked.isdisjoint(route):
                for c in route:
                    demand[w, cp_index[c]] += load
            else:
                # fraccion que se queda en la ruta original (cola en el chokepoint)
                for c in route:
                    demand[w, cp_index[c]] += load * (1 - reroute_frac)
                # fraccion reenrutada evitando los chokepoints bloqueados
                key = (i, j, blocked)
                if key not in alt_cache:
                    path = net.route(isos[i], isos[j], blocked)
                    alt_cache[key] = (
                        [c for c in path if c in CHOKEPOINTS] if path else None
                    )
                alt = alt_cache[key]
                if alt is None:
                    # sin alternativa viable: la fraccion tambien hace cola en origen
                    for c in route:
                        demand[w, cp_index[c]] += load * reroute_frac
                else:
                    for c in alt:
                        demand[w, cp_index[c]] += load * reroute_frac

    # --- calibracion POR chokepoint -> utilizacion base objetivo --- #
    # cada chokepoint se escala para que su utilizacion mediana en semanas SIN
    # shock iguale TARGET_UTIL[c]; asi los grandes cuellos operan cerca de
    # capacidad y un recorte de capacidad produce caidas de transito detectables.
    cal = np.ones(C)
    for k, c in enumerate(cps):
        no_shock = cap_mult[:, k] >= 0.999
        med = np.median(demand[no_shock, k]) if no_shock.any() else demand[:, k].mean()
        target = TARGET_UTIL.get(c, DEFAULT_TARGET_UTIL)
        cal[k] = target * nominal_weekly[k] / max(med, 1e-12)
    demand *= cal[None, :]

    # --- estacionalidad semanal + ruido --- #
    woy = weeks_dt.isocalendar().week.to_numpy()
    season = 1.0 + 0.05 * np.sin(2 * np.pi * woy / 52.0)
    noise = 1.0 + cfg.sim.base_noise * rng.standard_normal((W, C))
    demand = np.maximum(demand * season[:, None] * noise, 0.0)

    # --- capacidad, utilizacion, transitos (OBSERVABLES) --- #
    capacity = nominal_weekly[None, :] * cap_mult
    utilization = demand / np.maximum(capacity, 1e-9)
    transits = np.minimum(demand, capacity)                     # lo que realmente pasa

    # --- estres = indice de DISRUPCION logistica (para features/acoplamiento) --- #
    # combina congestion (cola por exceso de demanda) y perdida de capacidad
    # (cierres que se reenrutan: el chokepoint queda vacio pero la ruta esta rota).
    # NB: el detector de anomalias usa 'transits'/'utilization' (observables),
    # NO 'stress', para no introducir fuga de las etiquetas.
    congestion = _stress_from_util(utilization)
    cap_impairment = np.clip(1.0 - cap_mult, 0.0, 1.0)
    stress = np.maximum(congestion, cap_impairment)

    md = MaritimeData(
        weeks=weeks, chokepoints=cps, months=list(panel.months),
        transits=transits.astype(np.float32), capacity=capacity.astype(np.float32),
        utilization=utilization.astype(np.float32), stress=stress.astype(np.float32),
        labels=labels.astype(np.int8), events=events,
    )
    _log.info(
        "simulador AIS: W=%d semanas, C=%d chokepoints, %d eventos, "
        "%.1f%% semanas-chokepoint anomalas",
        W, C, len(events), 100 * labels.mean(),
    )
    return md
