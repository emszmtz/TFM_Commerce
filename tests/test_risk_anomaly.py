"""Tests del analisis de riesgo y de la deteccion de anomalias."""
import numpy as np

from tgflow.anomaly import (evaluate_maritime_detection, maritime_anomaly_scores,
                            robust_z_global)
from tgflow.risk import run_risk_analysis
from tgflow.risk.cascade import build_reliance, cascade, chokepoint_scenario
from tgflow.risk.fragility import chokepoint_exposure


def test_exposicion_en_rango_y_golfo_depende_de_hormuz(panel):
    exp = chokepoint_exposure(panel)
    assert (exp["country_exposure"] >= 0).all()
    ci = exp["chokepoints"].index("Strait of Hormuz")
    top = [exp["isos"][i] for i in np.argsort(exp["country_exposure"][:, ci])[::-1][:3]]
    assert {"ARE", "QAT", "IRN"} & set(top)
    assert (exp["country_hhi"] >= 0).all() and (exp["country_hhi"] <= 1).all()


def test_cascada_converge_y_amplifica(cfg, panel):
    w = build_reliance(cfg, panel)
    assert np.allclose(w.sum(axis=1), 1.0, atol=1e-6) or (w.sum(axis=1) <= 1.0 + 1e-6).all()
    r = chokepoint_scenario(cfg, panel, ["Suez Canal", "Bab-el-Mandeb"])
    d = r["country_risk"]
    assert (d >= 0).all() and (d <= 1).all()
    assert r["amplification"] >= 1.0                  # la red amplifica el shock directo


def test_escenario_taiwan_afecta_semiconductores(cfg, panel):
    R = run_risk_analysis(cfg, panel)
    sec_risk = dict(R["escenarios"]["Caida proveedor TWN"]["top_sectores"])
    top_sector = R["escenarios"]["Caida proveedor TWN"]["top_sectores"][0][0]
    assert top_sector == "electronics_semicon"


def test_deteccion_maritima_supera_azar(md):
    res = evaluate_maritime_detection(md)
    g = res["z_robusto_global"]
    assert g["ROC_AUC"] > 0.75                        # claramente mejor que el azar
    assert g["PR_AUC"] > g["prevalencia"]             # mejor que la prevalencia base
    assert res["recall_eventos"] >= 0.7               # detecta la mayoria de eventos


def test_robust_z_shape(md):
    z = robust_z_global(md.transits)
    assert z.shape == md.transits.shape
    assert maritime_anomaly_scores(md).shape == md.transits.shape
