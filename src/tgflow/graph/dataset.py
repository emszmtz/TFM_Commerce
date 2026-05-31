"""Datasets PyTorch: ventanas espaciotemporales, splits cronologicos, escalado.

Una muestra es (X_win, A_win, y):
    X_win  [W, N, F]  features de nodo de los W meses de entrada
    A_win  [W, N, N]  adyacencias normalizadas de esos meses
    y      [N, S]     objetivo: log-exportaciones estandarizadas del mes a predecir

Particion estrictamente temporal (train antes que val antes que test) y escalado
ajustado SOLO con datos de train -> sin fuga de futuro.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ..utils import get_logger
from .temporal import GraphTensors

_log = get_logger("tgflow.dataset")


@dataclass
class Standardizer:
    """Estandariza por la ultima dimension (feature/sector). Reversible."""
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray) -> "Standardizer":
        flat = x.reshape(-1, x.shape[-1])
        return cls(flat.mean(0), flat.std(0) + 1e-6)

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std

    def inverse(self, x: np.ndarray) -> np.ndarray:
        return x * self.std + self.mean


def make_splits(n_samples: int, val_frac: float, test_frac: float) -> dict[str, np.ndarray]:
    """Indices de muestra (cronologicos) para train/val/test."""
    n_test = int(round(test_frac * n_samples))
    n_val = int(round(val_frac * n_samples))
    n_train = n_samples - n_val - n_test
    if n_train <= 0:
        raise ValueError("ventana/splits dejan train vacio; reduce window o fracs")
    idx = np.arange(n_samples)
    return {"train": idx[:n_train], "val": idx[n_train:n_train + n_val],
            "test": idx[n_train + n_val:]}


class TemporalGraphDataset(Dataset):
    def __init__(self, X, A, Y, anom, targets: np.ndarray, window: int):
        self.X, self.A, self.Y, self.anom = X, A, Y, anom
        self.targets = targets          # indices de mes objetivo
        self.window = window

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, i: int):
        t = int(self.targets[i])
        s = slice(t - self.window, t)
        return (
            torch.from_numpy(self.X[s]),      # [W,N,F]
            torch.from_numpy(self.A[s]),      # [W,N,N]
            torch.from_numpy(self.Y[t]),      # [N,S] objetivo (nivel)
            torch.from_numpy(self.Y[t - 1]),  # [N,S] ultimo valor (base para delta)
            torch.tensor(t),                  # indice de mes (para trazabilidad)
        )


@dataclass
class DataBundle:
    train: DataLoader
    val: DataLoader
    test: DataLoader
    x_scaler: Standardizer
    y_scaler: Standardizer
    gt: GraphTensors
    splits: dict[str, np.ndarray]      # indices de mes objetivo por particion
    window: int

    @property
    def F(self) -> int:
        return self.gt.F

    @property
    def N(self) -> int:
        return self.gt.N

    @property
    def S(self) -> int:
        return self.gt.S


def build_dataloaders(cfg, gt: GraphTensors) -> DataBundle:
    """Construye dataloaders con escalado ajustado en train y splits temporales."""
    window = int(cfg.graph.window)
    T = gt.T
    target_months = np.arange(window, T)            # se predice el mes t desde [t-W, t-1]
    splits_local = make_splits(len(target_months), cfg.train.val_frac, cfg.train.test_frac)
    # indices de mes objetivo por particion
    splits = {k: target_months[v] for k, v in splits_local.items()}

    last_train_input = int(splits["train"].max())   # ultimo mes objetivo de train
    # estadisticos SOLO con meses de train (entradas hasta last_train_input-1)
    x_fit = gt.X[:last_train_input]
    logY = np.log1p(np.maximum(gt.Y, 0.0))
    y_fit = logY[:last_train_input]

    x_scaler = Standardizer.fit(x_fit)
    y_scaler = Standardizer.fit(y_fit)

    Xs = x_scaler.transform(gt.X).astype(np.float32)
    Ys = y_scaler.transform(logY).astype(np.float32)
    A = gt.A.astype(np.float32)

    def _loader(name: str, shuffle: bool) -> DataLoader:
        ds = TemporalGraphDataset(Xs, A, Ys, gt.node_anom, splits[name], window)
        return DataLoader(ds, batch_size=cfg.train.batch_size, shuffle=shuffle,
                          num_workers=cfg.train.num_workers)

    bundle = DataBundle(
        train=_loader("train", shuffle=True),
        val=_loader("val", shuffle=False),
        test=_loader("test", shuffle=False),
        x_scaler=x_scaler, y_scaler=y_scaler, gt=gt, splits=splits, window=window,
    )
    _log.info(
        "dataloaders: %d muestras (train=%d val=%d test=%d) | W=%d N=%d F=%d S=%d | "
        "train<=%s val<=%s test<=%s",
        len(target_months), len(splits["train"]), len(splits["val"]), len(splits["test"]),
        window, gt.N, gt.F, gt.S,
        gt.months[int(splits["train"].max())], gt.months[int(splits["val"].max())],
        gt.months[int(splits["test"].max())],
    )
    return bundle
