"""Figuras matplotlib para la memoria del TFM (se guardan en reports/figures)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from ..anomaly import maritime_anomaly_scores  # noqa: E402
from ..data.geo import COUNTRY_PORTS, CHOKEPOINTS, WAYPOINTS, get_network  # noqa: E402

plt.rcParams.update({"figure.dpi": 120, "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.axisbelow": True})

_C = {"tgcn": "#d1495b", "real": "#2e4057", "ais": "#00798c", "warn": "#edae49"}


def _save(fig, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def plot_chokepoint_map(cfg) -> str:
    """Mapa esquematico: red maritima, chokepoints, puertos y una ruta + su desvio."""
    net = get_network()
    fig, ax = plt.subplots(figsize=(11, 5.6))
    # aristas de la red
    for u, v in net.graph.edges():
        (la, lo), (lb, lob) = net._coord(u), net._coord(v)
        ax.plot([lo, lob], [la, lb], color="0.85", lw=0.8, zorder=1)
    # waypoints
    for name, (la, lo) in WAYPOINTS.items():
        ax.plot(lo, la, ".", color="0.6", ms=4, zorder=2)
    # puertos de paises
    for iso, p in COUNTRY_PORTS.items():
        ax.plot(p.lon, p.lat, "o", color=_C["real"], ms=3, zorder=3)
        ax.annotate(iso, (p.lon, p.lat), fontsize=5, color=_C["real"],
                    xytext=(2, 2), textcoords="offset points")
    # chokepoints
    for name, cp in CHOKEPOINTS.items():
        col = _C["warn"] if cp.kind == "cabo" else _C["tgcn"]
        ax.plot(cp.lon, cp.lat, "^", color=col, ms=9, zorder=4,
                markeredgecolor="k", markeredgewidth=0.4)
        ax.annotate(name, (cp.lon, cp.lat), fontsize=6, fontweight="bold",
                    xytext=(3, -8), textcoords="offset points")

    def _draw_route(a, b, blocked, color, style, label):
        path = net.route(a, b, blocked)
        if not path:
            return
        xs = [net._coord(n)[1] for n in path]
        ys = [net._coord(n)[0] for n in path]
        ax.plot(xs, ys, style, color=color, lw=2.2, zorder=5, label=label)

    _draw_route("CHN", "DEU", None, _C["ais"], "-", "CHN->DEU (Suez)")
    _draw_route("CHN", "DEU", frozenset({"Suez Canal", "Bab-el-Mandeb"}),
                _C["warn"], "--", "CHN->DEU (desvio Mar Rojo)")
    ax.set(xlim=(-180, 200), ylim=(-60, 75),
           xlabel="Longitud", ylabel="Latitud",
           title="Red maritima del modelo: chokepoints, rutas y reenrutamiento")
    ax.legend(loc="lower left", fontsize=7)
    return _save(fig, Path(cfg.paths.figures) / "01_mapa_chokepoints.png")


def plot_world_trade(cfg, panel) -> str:
    """Comercio mundial mensual reconstruido por el modelo gravitatorio."""
    fig, ax = plt.subplots(figsize=(10, 3.6))
    x = pd.to_datetime([f"{m}-01" for m in panel.months])
    ax.plot(x, panel.world_trade() / 1e12, color=_C["real"], lw=1.8)
    ax.set(ylabel="Comercio mundial (T USD/mes)",
           title="Comercio mundial mensual (modelo gravitatorio calibrado con PIB real)")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    return _save(fig, Path(cfg.paths.figures) / "02_comercio_mundial.png")


def plot_maritime_series(cfg, md, chokepoints=None) -> str:
    """Transitos semanales con ventanas de shock sombreadas, por chokepoint."""
    chokepoints = chokepoints or ["Suez Canal", "Bab-el-Mandeb", "Panama Canal"]
    x = pd.to_datetime(md.weeks)
    fig, axes = plt.subplots(len(chokepoints), 1, figsize=(10, 2.1 * len(chokepoints)),
                             sharex=True)
    for ax, c in zip(np.atleast_1d(axes), chokepoints):
        ci = md.cp_idx(c)
        ax.plot(x, md.transits[:, ci], color=_C["ais"], lw=1.0)
        for ev in md.events:
            if ev["chokepoint"] == c:
                ax.axvspan(pd.Timestamp(ev["start"]), pd.Timestamp(ev["end"]),
                           color=_C["tgcn"], alpha=0.22)
                ax.annotate(ev["name"], (pd.Timestamp(ev["start"]), ax.get_ylim()[1]),
                            fontsize=6, color=_C["tgcn"])
        ax.set_ylabel(c, fontsize=7)
    axes[0].set_title("Transitos semanales por chokepoint y eventos de disrupcion (ground-truth)")
    return _save(fig, Path(cfg.paths.figures) / "03_series_maritimas.png")


def plot_training_curves(cfg, history: dict) -> str:
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(history["train"], label="train", color=_C["real"])
    ax.plot(history["val"], label="val", color=_C["tgcn"])
    ax.set(xlabel="epoch", ylabel="MSE (escala estandarizada)",
           title="Curvas de entrenamiento del TGCN")
    ax.legend()
    return _save(fig, Path(cfg.paths.figures) / "04_curvas_entrenamiento.png")


def plot_model_comparison(cfg, forecast_results: dict) -> str:
    """Comparativa de MAE (log) por modelo, ordenada."""
    items = sorted(forecast_results.items(), key=lambda kv: kv[1]["MAE_log"])
    names = [k for k, _ in items]
    mae = [v["MAE_log"] for _, v in items]
    colors = [_C["tgcn"] if n in ("tgcn", "gconvgru") else "0.6" for n in names]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(names, mae, color=colors)
    ax.invert_yaxis()
    ax.set(xlabel="MAE (espacio log)", title="Prediccion de incrementos: TGCN vs baselines")
    for i, v in enumerate(mae):
        ax.text(v, i, f" {v:.4f}", va="center", fontsize=7)
    return _save(fig, Path(cfg.paths.figures) / "05_comparativa_modelos.png")


def plot_maritime_detection(cfg, md) -> str:
    """Curvas ROC y PR de la deteccion maritima de disrupciones."""
    scores = maritime_anomaly_scores(md, method="global").ravel()
    y = md.labels.ravel()
    fpr, tpr, _ = roc_curve(y, scores)
    prec, rec, _ = precision_recall_curve(y, scores)
    from sklearn.metrics import auc, average_precision_score
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    a1.plot(fpr, tpr, color=_C["ais"], lw=2, label=f"AUC={auc(fpr, tpr):.3f}")
    a1.plot([0, 1], [0, 1], "--", color="0.7")
    a1.set(xlabel="FPR", ylabel="TPR", title="ROC - deteccion maritima")
    a1.legend()
    a2.plot(rec, prec, color=_C["tgcn"], lw=2,
            label=f"AP={average_precision_score(y, scores):.3f}")
    a2.axhline(y.mean(), ls="--", color="0.7", label=f"azar={y.mean():.3f}")
    a2.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall")
    a2.legend()
    return _save(fig, Path(cfg.paths.figures) / "06_deteccion_maritima.png")


def plot_exposure_heatmap(cfg, risk: dict) -> str:
    """Mapa de calor de exposicion pais x chokepoint (top paises)."""
    exp = risk["exposicion_chokepoints"]["_country_exposure"]      # [N, C]
    cps = risk["exposicion_chokepoints"]["chokepoints"]
    isos = risk["isos"]
    keep = [i for i, c in enumerate(cps) if c != "Cape of Good Hope"]
    exp = exp[:, keep]
    cps = [cps[i] for i in keep]
    top = np.argsort(exp.sum(1))[::-1][:20]
    fig, ax = plt.subplots(figsize=(9, 6))
    im = ax.imshow(exp[top], aspect="auto", cmap="rocket_r" if "rocket_r"
                   in plt.colormaps() else "magma_r")
    ax.set_xticks(range(len(cps)))
    ax.set_xticklabels(cps, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels([isos[i] for i in top], fontsize=7)
    ax.set_title("Exposicion del comercio a chokepoints (fraccion del comercio del pais)")
    fig.colorbar(im, ax=ax, fraction=0.03)
    return _save(fig, Path(cfg.paths.figures) / "07_exposicion_chokepoints.png")


def plot_scenario_risk(cfg, risk: dict) -> str:
    """Riesgo sectorial por escenario (heatmap) + comercio en riesgo (barras)."""
    scen = risk["escenarios"]
    sectors = risk["sectors"]
    names = [n for n in scen if "_sector_risk" in scen[n]]
    M = np.array([scen[n]["_sector_risk"] for n in names])         # [E, S]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5),
                                 gridspec_kw={"width_ratios": [2.4, 1]})
    im = a1.imshow(M, aspect="auto", cmap="magma_r")
    a1.set_xticks(range(len(sectors)))
    a1.set_xticklabels(sectors, rotation=45, ha="right", fontsize=7)
    a1.set_yticks(range(len(names)))
    a1.set_yticklabels(names, fontsize=7)
    a1.set_title("Riesgo de disrupcion por sector y escenario")
    fig.colorbar(im, ax=a1, fraction=0.03)

    tar = [(n, scen[n].get("trade_at_risk_%", 0)) for n in names
           if scen[n].get("trade_at_risk_%")]
    tar.sort(key=lambda x: x[1])
    a2.barh([n for n, _ in tar], [v for _, v in tar], color=_C["tgcn"])
    a2.set(xlabel="% comercio en riesgo", title="Comercio en riesgo")
    return _save(fig, Path(cfg.paths.figures) / "08_riesgo_escenarios.png")


def plot_centrality(cfg, risk: dict) -> str:
    cent = risk["centralidad"]
    names = [n for n, _ in cent["eigenvector"][:12]]
    vals = [v for _, v in cent["eigenvector"][:12]]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(names, vals, color=_C["real"])
    ax.set(ylabel="Centralidad de autovector",
           title="Importancia sistemica en el grafo de comercio")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=7)
    return _save(fig, Path(cfg.paths.figures) / "09_centralidad.png")
