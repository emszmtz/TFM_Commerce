"""Genera un informe HTML autocontenido con figuras y metricas del pipeline."""
from __future__ import annotations

from pathlib import Path

from ..utils import get_logger
from . import plots

_log = get_logger("tgflow.report")

_CSS = """
body{font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;
 max-width:1100px;margin:0 auto;padding:24px;color:#1d2733;line-height:1.5}
h1{color:#2e4057;border-bottom:3px solid #d1495b;padding-bottom:8px}
h2{color:#2e4057;margin-top:34px;border-left:5px solid #00798c;padding-left:10px}
h3{color:#00798c}
table{border-collapse:collapse;margin:14px 0;font-size:14px;width:100%}
th,td{border:1px solid #d6dde3;padding:6px 10px;text-align:right}
th{background:#2e4057;color:#fff;text-align:center}
td:first-child,th:first-child{text-align:left}
tr:nth-child(even){background:#f4f7f9}
.best{background:#d1f7e0;font-weight:600}
img{max-width:100%;border:1px solid #e3e8ec;border-radius:6px;margin:10px 0}
.kpi{display:inline-block;background:#2e4057;color:#fff;border-radius:8px;
 padding:12px 18px;margin:6px;min-width:150px}
.kpi b{display:block;font-size:24px;color:#edae49}
.note{background:#fff8e6;border-left:4px solid #edae49;padding:10px 14px;font-size:14px}
.muted{color:#67757f;font-size:13px}
"""


def _table(headers, rows, best_col=None, best_min=True) -> str:
    th = "".join(f"<th>{h}</th>" for h in headers)
    body = ""
    if best_col is not None:
        vals = [r[best_col] for r in rows if isinstance(r[best_col], (int, float))]
        target = min(vals) if best_min else max(vals)
    for r in rows:
        tds = ""
        for ci, c in enumerate(r):
            cell = f"{c:.4f}" if isinstance(c, float) else str(c)
            klass = " class='best'" if (best_col == ci and c == target) else ""
            tds += f"<td{klass}>{cell}</td>"
        body += f"<tr>{tds}</tr>"
    return f"<table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>"


def _fmt_top(pairs, unit="") -> str:
    return ", ".join(f"<b>{n}</b> {v:.2f}{unit}" for n, v in pairs)


def build_report(cfg, panel, md, gt, history, forecast_results, ablation,
                 maritime_det, flow_det, risk) -> str:
    figdir = Path(cfg.paths.figures)
    _log.info("generando figuras...")
    f_map = plots.plot_chokepoint_map(cfg)
    f_trade = plots.plot_world_trade(cfg, panel)
    f_mar = plots.plot_maritime_series(cfg, md)
    f_train = plots.plot_training_curves(cfg, history)
    f_cmp = plots.plot_model_comparison(cfg, forecast_results)
    f_det = plots.plot_maritime_detection(cfg, md)
    f_exp = plots.plot_exposure_heatmap(cfg, risk)
    f_scen = plots.plot_scenario_risk(cfg, risk)
    f_cent = plots.plot_centrality(cfg, risk)
    rel = lambda p: f"figures/{Path(p).name}"  # noqa: E731

    # --- tablas ---
    fc_rows = [[n, m["MAE_log"], m.get("MASE", float("nan")), m["R2_log"], m["sMAPE_%"]]
               for n, m in sorted(forecast_results.items(), key=lambda kv: kv[1]["MAE_log"])]
    fc_table = _table(["modelo", "MAE_log", "MASE", "R2", "sMAPE %"], fc_rows, best_col=1)

    mg = maritime_det["z_robusto_global"]
    det_rows = [
        ["z robusto global (propuesto)", mg["PR_AUC"], mg["ROC_AUC"], mg["F1"], mg["P@k"]],
        ["z robusto causal (online)", maritime_det["z_robusto_causal"]["PR_AUC"],
         maritime_det["z_robusto_causal"]["ROC_AUC"], maritime_det["z_robusto_causal"]["F1"],
         maritime_det["z_robusto_causal"]["P@k"]],
        ["baseline utilizacion", maritime_det["baseline_utilizacion"]["PR_AUC"],
         maritime_det["baseline_utilizacion"]["ROC_AUC"],
         maritime_det["baseline_utilizacion"]["F1"], maritime_det["baseline_utilizacion"]["P@k"]],
    ]
    det_table = _table(["detector", "PR-AUC", "ROC-AUC", "F1", "P@k"], det_rows,
                       best_col=2, best_min=False)

    # escenarios de riesgo
    scen = risk["escenarios"]
    scen_rows = []
    for n, s in scen.items():
        top_sec = s["top_sectores"][0]
        scen_rows.append([n, s.get("trade_at_risk_%", "-"), s.get("amplificacion", "-"),
                          f"{top_sec[0]} ({top_sec[1]:.2f})"])
    scen_table = _table(["escenario", "% comercio en riesgo", "amplificacion",
                         "sector mas afectado"], scen_rows)

    abl = ablation
    abl_note = (f"MAE con AIS = {abl['tgcn_con_maritimo']['MAE_log']:.4f} | "
                f"sin AIS = {abl['tgcn_sin_maritimo']['MAE_log']:.4f} "
                f"(efecto {abl['mejora_%_por_maritimo']:+.1f}%).")

    html = f"""<!doctype html><html lang="es"><head><meta charset="utf-8">
<title>TFM - Riesgo de disrupcion en cadenas de suministro</title>
<style>{_CSS}</style></head><body>
<h1>Modelos de grafos temporales para el riesgo de disrupcion en cadenas de suministro globales</h1>
<p class="muted">Informe generado automaticamente por el pipeline <code>tgflow</code>.
Datos: comercio (modelo gravitatorio calibrado con PIB real del Banco Mundial) +
simulador AIS maritimo con shocks reales etiquetados. Fuente del panel: {gt.meta.get('source','')}.</p>

<div>
<div class="kpi">Comercio mundial<b>{panel.world_trade().mean()*12/1e12:.1f} T$/a</b></div>
<div class="kpi">Paises x sectores<b>{panel.N} x {panel.S}</b></div>
<div class="kpi">Deteccion maritima (ROC-AUC)<b>{mg['ROC_AUC']:.2f}</b></div>
<div class="kpi">Eventos detectados<b>{maritime_det['eventos_detectados']}</b></div>
<div class="kpi">Mejor MASE (forecast)<b>{min(m.get('MASE',9) for m in forecast_results.values()):.2f}</b></div>
</div>

<h2>1. Sistema maritimo: chokepoints y rutas</h2>
<p>El oceano se modela como un grafo de cuencas y chokepoints; la ruta dominante entre
paises es el camino de minima distancia. Bajo un cierre severo el trafico se reenruta
(p.ej. Asia-Europa por el Cabo de Buena Esperanza al cerrarse el Mar Rojo).</p>
<img src="{rel(f_map)}">

<h2>2. Datos de comercio</h2>
<img src="{rel(f_trade)}">

<h2>3. Simulador AIS y eventos de disrupcion</h2>
<p>Transitos semanales por chokepoint; sombreado = ventanas de shock reales
(Ever Given, sequia de Panama, crisis del Mar Rojo, etc.), que constituyen el
ground-truth de la deteccion de anomalias.</p>
<img src="{rel(f_mar)}">

<h2>4. Prediccion de flujos (Temporal GNN vs baselines)</h2>
<p>Tarea: predecir el <i>incremento</i> mensual de exportaciones por pais y sector
(predecir el nivel es trivial por la alta persistencia del comercio en log).
Los modelos profundos baten a los baselines naive; entre ellos el rendimiento es
similar, indicando que la estructura predecible es esencialmente estacional/autorregresiva.</p>
{fc_table}
<div class="note">Ablacion de la señal AIS (nowcasting): {abl_note}
El AIS aporta sobre todo en la <b>deteccion</b> y en los <i>onsets</i> de disrupcion,
no tanto en el MAE agregado del forecast a 1 mes.</div>
<img src="{rel(f_cmp)}"><img src="{rel(f_train)}">

<h2>5. Deteccion de anomalias / disrupciones</h2>
<h3>5.1 Chokepoints maritimos (señal AIS, ground-truth de shocks)</h3>
{det_table}
<p class="muted">Recall a nivel de evento: {maritime_det['eventos_detectados']} eventos detectados.
Deteccion de anomalias de flujo de arista (propagacion al comercio):
PR-AUC={flow_det['arista_estado']['PR_AUC']:.3f}, ROC-AUC={flow_det['arista_estado']['ROC_AUC']:.3f}.</p>
<img src="{rel(f_det)}">

<h2>6. Fragilidad logistica y exposicion a chokepoints</h2>
<p>Paises mas dependientes de un unico chokepoint (HHI):
{_fmt_top(risk['exposicion_chokepoints']['paises_mas_dependientes_HHI'][:6])}.</p>
<p>Paises mas fragiles por concentracion de proveedores:
{_fmt_top(risk['fragilidad_proveedores']['paises_mas_fragiles'][:6])}.</p>
<img src="{rel(f_exp)}">
<img src="{rel(f_cent)}">

<h2>7. Riesgo de disrupcion sectorial (escenarios + cascada)</h2>
<p>Cada escenario cierra un chokepoint (o un proveedor clave) y propaga la escasez
por el grafo de comercio. La <b>amplificacion</b> mide cuanto crece la disrupcion por
los efectos de red (cascada) frente al impacto directo.</p>
{scen_table}
<img src="{rel(f_scen)}">

<hr><p class="muted">Pipeline reproducible: <code>make all</code>. Semilla {cfg.seed}.
Dispositivo {cfg.device}.</p>
</body></html>"""

    out = Path(cfg.paths.reports) / "report.html"
    out.write_text(html, encoding="utf-8")
    _log.info("informe HTML escrito en %s", out)
    return str(out)
