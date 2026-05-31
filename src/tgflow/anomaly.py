"""Deteccion de anomalias y evaluacion contra el ground-truth de shocks.

Dos tareas:
  A) MARITIMA (señal limpia): detectar disrupciones de chokepoint a partir de las
     series OBSERVABLES (transitos, utilizacion) con un detector robusto online
     (z robusto causal = residuo frente a la mediana movil pasada). Se evalua
     contra las etiquetas de shock del simulador. Es el resultado principal.
  B) FLUJO COMERCIAL (espaciotemporal): puntuar pais-meses anomalos por el residuo
     de prediccion del TGCN y evaluar contra las anomalias de flujo del acoplamiento.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from .utils import get_logger

_log = get_logger("tgflow.anomaly")


# --------------------------------------------------------------------------- #
# Detector: z robusto causal (residuo frente a mediana/MAD de la ventana pasada)
# --------------------------------------------------------------------------- #
def robust_z_global(arr: np.ndarray) -> np.ndarray:
    """z robusto por columna frente a la mediana/MAD GLOBAL (estado). arr->z [W,C].

    Adecuado para detectar el ESTADO de disrupcion (toda la ventana del shock):
    una mediana movil corta se adaptaria a los shocks largos y los perderia.
    """
    med = np.median(arr, axis=0, keepdims=True)
    mad = np.median(np.abs(arr - med), axis=0, keepdims=True)
    return (arr - med) / (1.4826 * mad + 1e-6)


def robust_z_causal(arr: np.ndarray, window: int = 26) -> np.ndarray:
    """z robusto CAUSAL (online): residuo frente a la mediana movil pasada. [W,C]."""
    df = pd.DataFrame(arr)
    med = df.rolling(window, min_periods=window // 2).median().shift(1)
    mad = (df - med).abs().rolling(window, min_periods=window // 2).median().shift(1)
    return ((df - med) / (1.4826 * mad + 1e-6)).to_numpy()


def maritime_anomaly_scores(md, method: str = "global", window: int = 26) -> np.ndarray:
    """Score de anomalia [W, C]: caida de transitos O subida de utilizacion."""
    z = robust_z_global if method == "global" else (lambda a: robust_z_causal(a, window))
    drop = np.clip(-z(md.transits), 0, None)        # caida de transitos
    spike = np.clip(z(md.utilization), 0, None)     # pico de congestion
    return np.nan_to_num(np.fmax(drop, spike), nan=0.0)


# --------------------------------------------------------------------------- #
# Metricas
# --------------------------------------------------------------------------- #
def _detection_metrics(labels: np.ndarray, scores: np.ndarray) -> dict:
    """PR-AUC, ROC-AUC, mejor F1 y precision@k sobre celdas validas."""
    y = labels.ravel().astype(int)
    s = scores.ravel().astype(float)
    valid = np.isfinite(s)
    y, s = y[valid], s[valid]
    if y.sum() == 0 or y.sum() == len(y):
        return {"PR_AUC": float("nan"), "ROC_AUC": float("nan"),
                "F1": float("nan"), "P@k": float("nan"), "prevalencia": float(y.mean())}
    pr_auc = float(average_precision_score(y, s))
    roc_auc = float(roc_auc_score(y, s))
    # mejor F1 barriendo umbrales (cuantiles del score)
    thr = np.quantile(s, np.linspace(0.5, 0.999, 60))
    f1s = [f1_score(y, (s >= t).astype(int), zero_division=0) for t in thr]
    best = int(np.argmax(f1s))
    # precision@k con k = nº de positivos reales
    k = int(y.sum())
    topk = np.argsort(s)[::-1][:k]
    p_at_k = float(y[topk].mean())
    return {"PR_AUC": pr_auc, "ROC_AUC": roc_auc, "F1": float(f1s[best]),
            "umbral_F1": float(thr[best]), "P@k": p_at_k, "prevalencia": float(y.mean())}


def evaluate_maritime_detection(md, window: int = 26) -> dict:
    """Evalua el detector marítimo y lo compara con baselines simples."""
    labels = md.labels
    out = {}

    # metodo propuesto: z robusto GLOBAL (estado) sobre transitos+utilizacion
    scores = maritime_anomaly_scores(md, method="global")
    out["z_robusto_global"] = _detection_metrics(labels, scores)

    # variante online (causal) -> detecta sobre todo onsets
    out["z_robusto_causal"] = _detection_metrics(
        labels, maritime_anomaly_scores(md, method="causal", window=window))

    # baseline: utilizacion absoluta (regla u>umbral)
    out["baseline_utilizacion"] = _detection_metrics(labels, md.utilization)

    # recall a nivel de EVENTO: fraccion de eventos con >=1 deteccion
    thr = out["z_robusto_global"]["umbral_F1"]
    detected = 0
    wdt = pd.to_datetime(md.weeks)
    for ev in md.events:
        ci = md.cp_idx(ev["chokepoint"])
        win = (wdt >= pd.Timestamp(ev["start"])) & (wdt <= pd.Timestamp(ev["end"]))
        if (scores[win, ci] >= thr).any():
            detected += 1
    out["recall_eventos"] = detected / max(len(md.events), 1)
    out["eventos_detectados"] = f"{detected}/{len(md.events)}"

    g = out["z_robusto_global"]
    _log.info("deteccion maritima: PR-AUC=%.3f ROC-AUC=%.3f F1=%.3f P@k=%.3f | eventos %s",
              g["PR_AUC"], g["ROC_AUC"], g["F1"], g["P@k"], out["eventos_detectados"])
    return out


# --------------------------------------------------------------------------- #
# B) Anomalias de FLUJO COMERCIAL (espaciotemporal)
# --------------------------------------------------------------------------- #
def edge_state_scores(gt) -> np.ndarray:
    """Score de ESTADO por arista-mes: caida sostenida del flujo i->j. [T, N, N].

    Las disrupciones golpean RUTAS concretas (no las exportaciones totales del
    pais), por eso la anomalia de flujo es de arista. z robusto global sobre el
    log-flujo de cada arista (deteccion retrospectiva).
    """
    z = robust_z_global(np.log1p(gt.edge_flow))       # [T, N, N]
    return np.clip(-z, 0, None)


def significant_edge_mask(gt, q: float = 0.6) -> np.ndarray:
    """Mascara [N,N] de aristas con flujo relevante (descarta ruido y diagonal)."""
    mean_flow = gt.edge_flow.mean(axis=0)
    thr = np.quantile(mean_flow[mean_flow > 0], q)
    mask = mean_flow >= thr
    np.fill_diagonal(mask, False)
    return mask


def evaluate_flow_detection(gt, test_idx) -> dict:
    """Evalua la deteccion de anomalias de flujo a nivel de ARISTA (estado)."""
    scores = edge_state_scores(gt)[test_idx]                    # [n, N, N]
    mask = np.broadcast_to(significant_edge_mask(gt)[None], scores.shape)
    out = {"arista_estado": _detection_metrics(
        gt.edge_anom[test_idx], np.where(mask, scores, np.nan))}
    s = out["arista_estado"]
    _log.info("deteccion de flujo (arista/estado): PR-AUC=%.3f ROC-AUC=%.3f F1=%.3f P@k=%.3f",
              s["PR_AUC"], s["ROC_AUC"], s["F1"], s["P@k"])
    return out
