"""Grafo temporal: acoplamiento maritimo->comercio y tensores para el modelo.

Pasos:
  1. couple_maritime_to_trade: la disrupcion de un chokepoint reduce el comercio
     de las rutas que lo atraviesan (mas en sectores poco sustituibles). Genera
     etiquetas ground-truth de ANOMALIA DE FLUJO a nivel pais-mes.
  2. build_graph: ensambla features de nodo (export/import por sector + exposicion
     maritima), adyacencias normalizadas [T,N,N] y objetivos de prediccion.

Notas de diseno:
  * La exposicion maritima de un nodo usa solo congestion OBSERVADA hasta el mes t;
    el objetivo es el comercio del mes t (se desplaza en el dataset). Asi el shock
    que empieza en t+1 no esta en la entrada -> genera residuo -> deteccion de onset.
  * La estandarizacion se hace en el dataset (ajustada solo en train) -> sin fuga.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..data.geo import chokepoint_names, get_network
from ..data.panel import TradePanel
from ..utils import get_logger

_log = get_logger("tgflow.graph")

FLOW_IMPACT = 0.70          # caida maxima de comercio en una ruta totalmente disrupta
DISRUPTION_THR = 0.40       # umbral de disrupcion de ruta para etiquetar anomalia
NODE_ANOM_FRAC = 0.12       # fraccion de export en rutas disruptas para anomalia de nodo


def exposure_weights(isos: list[str], total_mean: np.ndarray) -> np.ndarray:
    """Peso de exposicion [N, C]: fraccion del comercio del pais i que pasa por c.

    total_mean[i,j] = comercio medio i<->j (exportaciones; se simetriza dentro).
    """
    net = get_network()
    cps = chokepoint_names()
    cp_idx = {c: k for k, c in enumerate(cps)}
    N, C = len(isos), len(cps)
    W = np.zeros((N, C))
    trade = total_mean + total_mean.T                       # comercio bidireccional
    for i, a in enumerate(isos):
        denom = trade[i].sum()
        if denom <= 0:
            continue
        for j, b in enumerate(isos):
            if i == j or trade[i, j] <= 0:
                continue
            for c in net.route_chokepoints(a, b):
                W[i, cp_idx[c]] += trade[i, j]
        W[i] /= denom
    return W


def couple_maritime_to_trade(
    cfg, panel: TradePanel, monthly_stress: np.ndarray, monthly_shock: np.ndarray
):
    """Aplica la disrupcion maritima al comercio y etiqueta anomalias de flujo.

    monthly_stress[T,C]: indice continuo de disrupcion (magnitud del bache).
    monthly_shock[T,C]:  ground-truth {0,1} de evento de shock (etiquetas).
    Devuelve (panel_acoplado, route_disruption[T,N,N], node_anom[T,N]).
    """
    net = get_network()
    cps = chokepoint_names()
    cp_idx = {c: k for k, c in enumerate(cps)}
    isos, sectors = panel.isos, panel.sectors
    T, S, N = panel.T, panel.S, panel.N

    # chokepoints por ruta i->j
    route_cps = {
        (i, j): [cp_idx[c] for c in net.route_chokepoints(isos[i], isos[j])]
        for i in range(N) for j in range(N) if i != j
    }
    # disrupcion continua por ruta (para el acoplamiento)  [T,N,N]
    disruption = np.zeros((T, N, N), dtype=np.float32)
    # shock real por ruta (para las etiquetas)             [T,N,N]
    route_shock = np.zeros((T, N, N), dtype=np.float32)
    for (i, j), ks in route_cps.items():
        if ks:
            disruption[:, i, j] = monthly_stress[:, ks].max(axis=1)
            route_shock[:, i, j] = monthly_shock[:, ks].max(axis=1)

    # multiplicador de caida por sector (menor sustituibilidad -> mayor impacto)
    sub = np.array([cfg.data.sectors[s].substitutability for s in sectors])  # [S]
    sector_sens = 1.0 - 0.5 * sub                                            # [S] en [0.5,1]
    flow_mult = 1.0 - FLOW_IMPACT * disruption[:, None, :, :] * sector_sens[None, :, None, None]
    flow_mult = np.clip(flow_mult, 0.05, 1.0).astype(np.float32)

    coupled = TradePanel(
        months=panel.months, sectors=sectors, isos=isos,
        flows=(panel.flows * flow_mult).astype(np.float32),
        source=panel.source + "+maritime_coupling", meta=dict(panel.meta),
    )

    # etiqueta de anomalia de NODO: fraccion de export en rutas BAJO SHOCK real
    exports_pair = coupled.total_flow()                      # [T,N,N] (i exporta a j)
    exp_total = exports_pair.sum(axis=2) + 1e-9              # [T,N]
    exp_disrupted = (exports_pair * route_shock).sum(axis=2) # [T,N]
    node_anom = ((exp_disrupted / exp_total) >= NODE_ANOM_FRAC).astype(np.int8)
    edge_anom = (route_shock > 0).astype(np.int8)            # anomalia de ARISTA (ruta)

    _log.info("acoplamiento: %.1f%% pais-mes y %.1f%% arista-mes con anomalia de flujo",
              100 * node_anom.mean(), 100 * edge_anom.mean())
    return coupled, disruption, node_anom, edge_anom


def normalize_adjacency(flow: np.ndarray) -> np.ndarray:
    """Adyacencia normalizada simetrica con self-loops (estilo GCN). [T,N,N].

    Pesos = log1p(flujo) simetrizado; A_hat = D^-1/2 (A+I) D^-1/2.
    """
    A = np.log1p(np.maximum(flow, 0.0))
    A = 0.5 * (A + np.transpose(A, (0, 2, 1)))               # simetrizar
    N = A.shape[1]
    A = A + np.eye(N, dtype=A.dtype)[None]                   # self-loops
    deg = A.sum(axis=2)                                      # [T,N]
    dinv = 1.0 / np.sqrt(np.maximum(deg, 1e-9))
    A_hat = A * dinv[:, :, None] * dinv[:, None, :]
    return A_hat.astype(np.float32)


@dataclass
class GraphTensors:
    months: list[str]
    isos: list[str]
    sectors: list[str]
    feature_names: list[str]
    X: np.ndarray              # [T, N, F] features de nodo (sin estandarizar)
    A: np.ndarray              # [T, N, N] adyacencia normalizada
    Y: np.ndarray              # [T, N, S] objetivo: exportaciones por sector (crudas)
    stress_exposure: np.ndarray  # [T, N] exposicion maritima del nodo
    node_anom: np.ndarray      # [T, N] etiqueta de anomalia de flujo de nodo {0,1}
    edge_flow: np.ndarray      # [T, N, N] flujo comercial agregado (crudo)
    edge_anom: np.ndarray      # [T, N, N] etiqueta de anomalia de flujo de arista {0,1}
    use_maritime: bool = True
    meta: dict = field(default_factory=dict)

    @property
    def T(self) -> int:
        return len(self.months)

    @property
    def N(self) -> int:
        return len(self.isos)

    @property
    def F(self) -> int:
        return self.X.shape[2]

    @property
    def S(self) -> int:
        return len(self.sectors)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, X=self.X, A=self.A, Y=self.Y,
            stress_exposure=self.stress_exposure, node_anom=self.node_anom,
            edge_flow=self.edge_flow, edge_anom=self.edge_anom,
            months=np.array(self.months), isos=np.array(self.isos),
            sectors=np.array(self.sectors), feature_names=np.array(self.feature_names),
            use_maritime=np.array(self.use_maritime),
        )

    @classmethod
    def load(cls, path: str | Path) -> "GraphTensors":
        d = np.load(Path(path), allow_pickle=True)
        return cls(
            months=list(d["months"]), isos=list(d["isos"]), sectors=list(d["sectors"]),
            feature_names=list(d["feature_names"]), X=d["X"], A=d["A"], Y=d["Y"],
            stress_exposure=d["stress_exposure"], node_anom=d["node_anom"],
            edge_flow=d["edge_flow"], edge_anom=d["edge_anom"],
            use_maritime=bool(d["use_maritime"]),
        )


def build_graph(cfg, panel: TradePanel, md) -> GraphTensors:
    """Ensambla los tensores del grafo temporal a partir del panel y el simulador.

    `md` es un MaritimeData; se usan su estres mensual (acoplamiento/features) y
    sus etiquetas mensuales de shock (ground-truth de anomalias de flujo).
    """
    use_maritime = bool(cfg.graph.use_maritime_stress)
    monthly_stress = md.monthly_stress()
    coupled, disruption, node_anom, edge_anom = couple_maritime_to_trade(
        cfg, panel, monthly_stress, md.monthly_labels()
    )

    exports = coupled.exports_by_sector()                    # [T,N,S]
    imports = coupled.imports_by_sector()                    # [T,N,S]

    # Indicador AIS por nodo: fraccion de las exportaciones del pais que viajan
    # por rutas congestionadas, ponderada por severidad. Usa cuotas de export
    # HISTORICAS (estaticas) y la disrupcion de rutas del mes -> anticipa el bache
    # de comercio. Es un indicador OBSERVABLE (congestion AIS + rutas conocidas),
    # no usa valores de comercio futuros.
    total_mean = coupled.total_flow().mean(axis=0)           # [N,N] (historico)
    export_share = total_mean / (total_mean.sum(axis=1, keepdims=True) + 1e-9)
    node_disr = np.einsum("ij,tij->ti", export_share, disruption).astype(np.float32)  # [T,N]
    stress_exp = node_disr

    # NOWCASTING: el AIS es un indicador ADELANTADO (congestion en tiempo real vs
    # comercio publicado con ~1-2 meses de retraso). Para predecir el comercio del
    # mes t si se dispone de la congestion de t -> feature adelantada un mes.
    stress_feat = np.concatenate([stress_exp[1:], stress_exp[-1:]], axis=0)  # lead-1

    # features de nodo: log1p(export_s), log1p(import_s) [, congestion AIS (lead)]
    feats = [np.log1p(exports), np.log1p(imports)]
    names = [f"exp_{s}" for s in coupled.sectors] + [f"imp_{s}" for s in coupled.sectors]
    if use_maritime:
        feats.append(stress_feat[:, :, None])
        names.append("maritime_stress")
    X = np.concatenate(feats, axis=2).astype(np.float32)     # [T,N,F]

    A = normalize_adjacency(coupled.total_flow())            # [T,N,N]
    Y = exports.astype(np.float32)                           # objetivo: export por sector

    gt = GraphTensors(
        months=coupled.months, isos=coupled.isos, sectors=coupled.sectors,
        feature_names=names, X=X, A=A, Y=Y, stress_exposure=stress_exp,
        node_anom=node_anom, edge_flow=coupled.total_flow().astype(np.float32),
        edge_anom=edge_anom, use_maritime=use_maritime,
        meta={"source": coupled.source},
    )
    _log.info("grafo temporal: X%s A%s Y%s (F=%d features/nodo)",
              X.shape, A.shape, Y.shape, gt.F)
    return gt
