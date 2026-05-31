"""Tests del panel comercial (gravitatorio) y del simulador AIS."""
import numpy as np
import pandas as pd


def test_panel_shape_y_validez(cfg, panel):
    assert panel.flows.shape == (panel.T, panel.S, panel.N, panel.N)
    assert np.isfinite(panel.flows).all()
    assert (panel.flows >= 0).all()
    # sin comercio consigo mismo
    for i in range(panel.N):
        assert panel.flows[:, :, i, i].sum() == 0


def test_comercio_mundial_plausible(panel):
    anual = panel.world_trade().mean() * 12 / 1e12
    assert 10 < anual < 40           # ~23 T USD/anio


def test_lider_exportador_es_grande(panel):
    t = panel.month_idx("2022-06")
    exp = panel.flows[t].sum(axis=(0, 2))
    assert panel.isos[int(np.argmax(exp))] in {"CHN", "USA"}


def test_simulador_eventos_y_etiquetas(md):
    assert len(md.events) == 7
    assert md.labels.sum() > 0
    assert md.monthly_stress().shape == (len(md.months), md.C)
    assert md.monthly_labels().shape == (len(md.months), md.C)


def test_ever_given_reduce_transitos(md):
    """Durante el Ever Given los transitos de Suez caen frente a las semanas previas."""
    ci = md.cp_idx("Suez Canal")
    wdt = pd.to_datetime(md.weeks)
    win = (wdt >= pd.Timestamp("2021-03-23")) & (wdt <= pd.Timestamp("2021-04-12"))
    pre = (wdt >= pd.Timestamp("2021-01-01")) & (wdt < pd.Timestamp("2021-03-23"))
    assert md.transits[win, ci].mean() < 0.5 * md.transits[pre, ci].mean()


def test_simulador_save_load(tmp_path, md):
    from tgflow.data.ais import MaritimeData
    fp = tmp_path / "md.npz"
    md.save(fp)
    md2 = MaritimeData.load(fp)
    assert np.allclose(md.stress, md2.stress)
    assert md2.events == md.events
