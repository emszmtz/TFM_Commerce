"""Tests del grafo temporal y de los dataloaders (sin fuga temporal)."""
import numpy as np


def test_grafo_shapes_y_adyacencia(gt):
    T, N, S = gt.T, gt.N, gt.S
    assert gt.X.shape == (T, N, 2 * S + (1 if gt.use_maritime else 0))
    assert gt.A.shape == (T, N, N)
    assert gt.Y.shape == (T, N, S)
    assert np.isfinite(gt.A).all()
    assert (gt.A >= 0).all()


def test_anomalias_concentradas_en_shocks(gt):
    """Las anomalias de arista deben concentrarse en meses de shock, no en los tranquilos."""
    edge_per_month = gt.edge_anom.reshape(gt.T, -1).mean(axis=1)
    quiet = [gt.months.index(m) for m in ["2016-06", "2017-03", "2018-09"]]
    assert max(edge_per_month[q] for q in quiet) == 0
    assert edge_per_month.max() > 0


def test_split_temporal_sin_fuga(bundle, gt):
    s = bundle.splits
    assert s["train"].max() < s["val"].min()
    assert s["val"].max() < s["test"].min()


def test_inversion_objetivo(bundle, gt):
    """Invertir el escalado del objetivo recupera las exportaciones crudas."""
    import torch
    xb, ab, yb, ypb, tb = next(iter(bundle.test))
    rec = np.expm1(bundle.y_scaler.inverse(yb[0].numpy()))
    assert np.allclose(rec, gt.Y[int(tb[0])], rtol=1e-3, atol=1e3)


def test_features_estandarizadas(bundle):
    xb, *_ = next(iter(bundle.train))
    assert abs(float(xb.mean())) < 0.5
    assert 0.5 < float(xb.std()) < 1.5
