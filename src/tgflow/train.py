"""Entrenamiento de los modelos de prediccion (TGCN y baselines entrenables)."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .graph.dataset import DataBundle
from .models import build_model
from .utils import get_logger, set_seed

_log = get_logger("tgflow.train")


def _forward(model: nn.Module, xb, ab, yp, delta: bool):
    """Salida del modelo. En modo delta predice el incremento sobre el ultimo valor."""
    out = model(xb, ab)
    return yp + out if delta else out


@torch.no_grad()
def _eval_loss(model: nn.Module, loader, device: str, delta: bool) -> float:
    model.eval()
    total, n = 0.0, 0
    for xb, ab, yb, yp, _ in loader:
        xb, ab, yb, yp = xb.to(device), ab.to(device), yb.to(device), yp.to(device)
        pred = _forward(model, xb, ab, yp, delta)
        total += nn.functional.mse_loss(pred, yb, reduction="sum").item()
        n += yb.numel()
    return total / max(n, 1)


@torch.no_grad()
def predict(model: nn.Module, loader, device: str, delta: bool = True):
    """Devuelve (preds, trues, target_idx) en el espacio escalado del objetivo (nivel)."""
    model.eval()
    preds, trues, idx = [], [], []
    for xb, ab, yb, yp, tb in loader:
        pred = _forward(model, xb.to(device), ab.to(device), yp.to(device), delta)
        preds.append(pred.cpu().numpy())
        trues.append(yb.numpy())
        idx.append(tb.numpy())
    return (np.concatenate(preds), np.concatenate(trues), np.concatenate(idx))


def train_model(cfg, bundle: DataBundle, model_name: str, verbose: bool = True):
    """Entrena un modelo con early stopping. Devuelve (modelo_mejor, history)."""
    set_seed(cfg.seed)
    device = cfg.device
    delta = bool(cfg.model.get("delta", True))
    model = build_model(model_name, cfg, bundle.F, bundle.S, bundle.window).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.train.lr,
                           weight_decay=cfg.train.weight_decay)

    best_val, best_state, patience = float("inf"), None, 0
    history = {"train": [], "val": []}
    nparams = sum(p.numel() for p in model.parameters())
    _log.info("entrenando '%s' (%d parametros, delta=%s) en %s",
              model_name, nparams, delta, device)

    for epoch in range(1, cfg.train.epochs + 1):
        model.train()
        run, n = 0.0, 0
        for xb, ab, yb, yp, _ in bundle.train:
            xb, ab, yb, yp = xb.to(device), ab.to(device), yb.to(device), yp.to(device)
            opt.zero_grad()
            loss = nn.functional.mse_loss(_forward(model, xb, ab, yp, delta), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            opt.step()
            run += loss.item() * len(xb)
            n += len(xb)
        tr = run / max(n, 1)
        val = _eval_loss(model, bundle.val, device, delta)
        history["train"].append(tr)
        history["val"].append(val)

        if val < best_val - 1e-5:
            best_val, best_state, patience = val, copy.deepcopy(model.state_dict()), 0
        else:
            patience += 1
        if verbose and (epoch % 10 == 0 or epoch == 1):
            _log.info("  epoch %3d | train %.4f | val %.4f | best %.4f (p=%d)",
                      epoch, tr, val, best_val, patience)
        if patience >= cfg.train.early_stopping_patience:
            _log.info("  early stopping en epoch %d (best val %.4f)", epoch, best_val)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    ckpt = Path(cfg.paths.checkpoints) / f"{model_name}.pt"
    torch.save({"state_dict": model.state_dict(), "history": history,
                "model_name": model_name, "best_val": best_val}, ckpt)
    _log.info("  '%s' guardado en %s (best val %.4f)", model_name, ckpt.name, best_val)
    return model, history
