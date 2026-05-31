"""Evaluacion de prediccion: metricas, benchmark TGCN vs baselines y ablations."""
from __future__ import annotations

import numpy as np

from .graph.dataset import DataBundle
from .models import ANALYTICAL_BASELINES, is_analytical
from .models.baselines import analytical_predictions
from .train import predict, train_model
from .utils import get_logger

_log = get_logger("tgflow.evaluate")


def forecast_metrics(pred_scaled, true_scaled, y_scaler, naive_mae_log: float | None = None,
                     shock_mask: np.ndarray | None = None):
    """Metricas en espacio log (objetivo) y sMAPE en espacio crudo (USD).

    shock_mask [n, N]: si se da, ademas se reporta el MAE_log en pais-meses bajo
    shock vs en regimen normal (donde brilla el modelo espaciotemporal).
    """
    log_pred = y_scaler.inverse(pred_scaled)
    log_true = y_scaler.inverse(true_scaled)
    err = log_pred - log_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((log_true - log_true.mean()) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-9)

    raw_pred, raw_true = np.expm1(log_pred), np.expm1(log_true)
    smape = float(np.mean(200.0 * np.abs(raw_pred - raw_true)
                          / (np.abs(raw_pred) + np.abs(raw_true) + 1e-6)))
    out = {"MAE_log": mae, "RMSE_log": rmse, "R2_log": r2, "sMAPE_%": smape}
    if naive_mae_log:
        out["MASE"] = mae / naive_mae_log
    if shock_mask is not None:
        ae = np.abs(err)                                  # [n, N, S]
        m = np.broadcast_to(shock_mask[:, :, None], ae.shape)
        out["MAE_log_shock"] = float(ae[m].mean()) if m.any() else float("nan")
        out["MAE_log_normal"] = float(ae[~m].mean()) if (~m).any() else float("nan")
    return out


def benchmark_forecast(cfg, bundle: DataBundle, model_names: list[str] | None = None):
    """Entrena/evalua todos los modelos en test. Devuelve (resultados, artefactos).

    artefactos['tgcn'] = (modelo, pred_scaled, true_scaled, target_idx) para
    reutilizar en la deteccion de anomalias por residuo.
    """
    if model_names is None:
        model_names = ["tgcn", "static_gcn", "gru", "mlp"] + ANALYTICAL_BASELINES

    delta = bool(cfg.model.get("delta", True))
    # objetivo escalado para baselines analiticos
    logY = np.log1p(np.maximum(bundle.gt.Y, 0.0))
    Ys = bundle.y_scaler.transform(logY)
    test_idx = bundle.splits["test"]
    train_idx = bundle.splits["train"]
    shock_mask = (bundle.gt.node_anom[test_idx] > 0)        # [n_test, N]

    # denominador MASE: error de la persistencia (predecir el ultimo valor) en test
    pers_pred = analytical_predictions("persistence", Ys, test_idx, train_idx, bundle.window)
    naive_mae = float(np.mean(np.abs(bundle.y_scaler.inverse(pers_pred)
                                     - bundle.y_scaler.inverse(Ys[test_idx]))))

    results: dict[str, dict] = {}
    artifacts: dict[str, tuple] = {}

    for name in model_names:
        if is_analytical(name):
            pred = analytical_predictions(name, Ys, test_idx, train_idx, bundle.window)
            true = Ys[test_idx]
        else:
            model, hist = train_model(cfg, bundle, name, verbose=(name == "tgcn"))
            pred, true, idx = predict(model, bundle.test, cfg.device, delta)
            if name == "tgcn":
                artifacts["tgcn"] = (model, pred, true, idx)
                artifacts["tgcn_history"] = hist
        results[name] = forecast_metrics(pred, true, bundle.y_scaler, naive_mae, shock_mask)
        _log.info("  %-15s MAE_log=%.4f R2=%.3f sMAPE=%.1f%% MASE=%.3f | shock=%.4f normal=%.4f",
                  name, results[name]["MAE_log"], results[name]["R2_log"],
                  results[name]["sMAPE_%"], results[name].get("MASE", float("nan")),
                  results[name]["MAE_log_shock"], results[name]["MAE_log_normal"])
    return results, artifacts


def ablation_maritime(cfg, bundle_with, bundle_without) -> dict:
    """Compara el TGCN con y sin la feature de estres maritimo."""
    delta = bool(cfg.model.get("delta", True))
    res = {}
    for tag, bundle in [("tgcn_con_maritimo", bundle_with),
                        ("tgcn_sin_maritimo", bundle_without)]:
        model, _ = train_model(cfg, bundle, "tgcn", verbose=False)
        pred, true, _ = predict(model, bundle.test, cfg.device, delta)
        res[tag] = forecast_metrics(pred, true, bundle.y_scaler)
        _log.info("  %-20s MAE_log=%.4f R2=%.3f", tag, res[tag]["MAE_log"], res[tag]["R2_log"])
    delta = 100 * (res["tgcn_sin_maritimo"]["MAE_log"] - res["tgcn_con_maritimo"]["MAE_log"]) \
        / max(res["tgcn_sin_maritimo"]["MAE_log"], 1e-9)
    res["mejora_%_por_maritimo"] = delta
    return res
