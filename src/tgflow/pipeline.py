"""Orquestacion del pipeline completo: datos -> grafo -> modelos -> riesgo -> informe.

Cada etapa persiste sus artefactos en data/processed y reports/, de modo que se
pueden ejecutar de forma independiente (scripts numerados / Makefile) o en cadena
en memoria con `run_all` (mas rapido para el demo).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .anomaly import evaluate_flow_detection, evaluate_maritime_detection
from .data.ais import MaritimeData, simulate
from .data.gravity import build_panel
from .data.panel import TradePanel
from .evaluate import ablation_maritime, benchmark_forecast
from .graph.dataset import build_dataloaders
from .graph.temporal import GraphTensors, build_graph
from .risk import run_risk_analysis
from .utils import get_logger, save_json, set_seed

_log = get_logger("tgflow.pipeline")


def _paths(cfg) -> dict[str, Path]:
    proc = Path(cfg.paths.data_processed)
    res = Path(cfg.paths.results)
    return {
        "panel": proc / "panel.npz",
        "maritime": proc / "maritime.npz",
        "graph": proc / "graph.npz",
        "graph_nomar": proc / "graph_nomar.npz",
        "forecast": res / "forecast.json",
        "anomaly": res / "anomaly.json",
        "risk": res / "risk.json",
    }


def _strip_private(obj):
    """Elimina claves '_...' (arrays grandes) para serializar a JSON."""
    if isinstance(obj, dict):
        return {k: _strip_private(v) for k, v in obj.items() if not k.startswith("_")}
    if isinstance(obj, (list, tuple)):
        return [_strip_private(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


# --------------------------------------------------------------------------- #
# Etapas individuales (persisten/cargan de disco)
# --------------------------------------------------------------------------- #
def run_data(cfg) -> tuple[TradePanel, MaritimeData]:
    set_seed(cfg.seed)
    p = _paths(cfg)
    panel = build_panel(cfg)
    md = simulate(cfg, panel)
    panel.save(p["panel"])
    md.save(p["maritime"])
    _log.info("datos guardados: %s, %s", p["panel"].name, p["maritime"].name)
    return panel, md


def run_graph(cfg, panel=None, md=None) -> GraphTensors:
    p = _paths(cfg)
    panel = panel or TradePanel.load(p["panel"])
    md = md or MaritimeData.load(p["maritime"])
    gt = build_graph(cfg, panel, md)
    gt.save(p["graph"])
    # variante sin AIS (para la ablacion)
    prev = cfg.graph.use_maritime_stress
    cfg.graph["use_maritime_stress"] = False
    build_graph(cfg, panel, md).save(p["graph_nomar"])
    cfg.graph["use_maritime_stress"] = prev
    _log.info("grafos guardados: %s, %s", p["graph"].name, p["graph_nomar"].name)
    return gt


def run_forecast(cfg, gt=None):
    p = _paths(cfg)
    gt = gt or GraphTensors.load(p["graph"])
    gt_nm = GraphTensors.load(p["graph_nomar"])
    bundle = build_dataloaders(cfg, gt)
    bundle_nm = build_dataloaders(cfg, gt_nm)
    results, artifacts = benchmark_forecast(cfg, bundle)
    abl = ablation_maritime(cfg, bundle, bundle_nm)
    payload = {"benchmark": results, "ablacion_maritimo": abl}
    save_json(payload, p["forecast"])
    return bundle, results, abl, artifacts


def run_anomaly(cfg, md=None, gt=None, bundle=None):
    p = _paths(cfg)
    md = md or MaritimeData.load(p["maritime"])
    gt = gt or GraphTensors.load(p["graph"])
    if bundle is None:
        bundle = build_dataloaders(cfg, gt)
    maritime_det = evaluate_maritime_detection(md)
    flow_det = evaluate_flow_detection(gt, bundle.splits["test"])
    save_json(_strip_private({"maritima": maritime_det, "flujo": flow_det}), p["anomaly"])
    return maritime_det, flow_det


def run_risk(cfg, panel=None):
    p = _paths(cfg)
    panel = panel or TradePanel.load(p["panel"])
    risk = run_risk_analysis(cfg, panel)
    save_json(_strip_private(risk), p["risk"])
    return risk


def run_report(cfg, panel, md, gt, history, forecast_results, ablation,
               maritime_det, flow_det, risk):
    from .viz import build_report
    return build_report(cfg, panel, md, gt, history, forecast_results,
                        ablation, maritime_det, flow_det, risk)


# --------------------------------------------------------------------------- #
# Pipeline completo en memoria
# --------------------------------------------------------------------------- #
def run_all(cfg) -> str:
    _log.info("=== PIPELINE COMPLETO (device=%s, seed=%d) ===", cfg.device, cfg.seed)
    panel, md = run_data(cfg)
    gt = run_graph(cfg, panel, md)
    bundle, forecast_results, ablation, artifacts = run_forecast(cfg, gt)
    history = artifacts.get("tgcn_history", {"train": [], "val": []})
    maritime_det, flow_det = run_anomaly(cfg, md, gt, bundle)
    risk = run_risk(cfg, panel)
    report = run_report(cfg, panel, md, gt, history, forecast_results, ablation,
                        maritime_det, flow_det, risk)
    _log.info("=== PIPELINE COMPLETO. Informe: %s ===", report)
    return report
