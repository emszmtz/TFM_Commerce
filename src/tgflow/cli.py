"""CLI de tgflow: orquesta las etapas del pipeline.

Ejemplos:
    tgflow all            # pipeline completo + informe
    tgflow data           # construye panel comercial + simulador AIS
    tgflow graph          # ensambla el grafo temporal
    tgflow forecast       # entrena y evalua TGCN vs baselines (+ ablacion)
    tgflow anomaly        # deteccion de anomalias (maritima + flujo)
    tgflow risk           # fragilidad, exposicion y cascada
    tgflow report         # regenera el informe HTML desde artefactos
"""
from __future__ import annotations

import argparse

from .config import Config
from . import pipeline as P
from .utils import get_logger

_log = get_logger("tgflow.cli")


def _cmd_report(cfg):
    """Regenera el informe cargando artefactos de disco y reejecutando lo necesario."""
    from .data.ais import MaritimeData
    from .data.panel import TradePanel
    from .graph.temporal import GraphTensors
    p = P._paths(cfg)
    panel = TradePanel.load(p["panel"])
    md = MaritimeData.load(p["maritime"])
    gt = GraphTensors.load(p["graph"])
    bundle, fc, abl, art = P.run_forecast(cfg, gt)
    mar, flow = P.run_anomaly(cfg, md, gt, bundle)
    risk = P.run_risk(cfg, panel)
    return P.run_report(cfg, panel, md, gt, art.get("tgcn_history", {"train": [], "val": []}),
                        fc, abl, mar, flow, risk)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tgflow", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["all", "data", "graph", "forecast",
                                          "anomaly", "risk", "report"])
    parser.add_argument("--config", default=None, help="ruta a un YAML de config")
    args = parser.parse_args(argv)

    cfg = Config.load(args.config)
    _log.info("etapa '%s' | device=%s seed=%d", args.stage, cfg.device, cfg.seed)

    if args.stage == "all":
        P.run_all(cfg)
    elif args.stage == "data":
        P.run_data(cfg)
    elif args.stage == "graph":
        P.run_graph(cfg)
    elif args.stage == "forecast":
        P.run_forecast(cfg)
    elif args.stage == "anomaly":
        P.run_anomaly(cfg)
    elif args.stage == "risk":
        P.run_risk(cfg)
    elif args.stage == "report":
        _cmd_report(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
