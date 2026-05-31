"""Carga de configuracion YAML con acceso por atributo y resolucion de rutas.

Uso:
    from tgflow.config import Config
    cfg = Config.load()                     # configs/default.yaml
    cfg.data.countries                      # acceso por atributo
    cfg.paths.figures                       # Path absoluto, ya creado
    cfg.device                              # backend torch resuelto
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .utils import ensure_dir, project_root, resolve_device


class DotDict(dict):
    """Diccionario con acceso por atributo y anidamiento recursivo."""

    def __init__(self, data: dict | None = None):
        super().__init__()
        for k, v in (data or {}).items():
            self[k] = self._wrap(v)

    @classmethod
    def _wrap(cls, v: Any) -> Any:
        if isinstance(v, dict):
            return cls(v)
        if isinstance(v, list):
            return [cls._wrap(x) for x in v]
        return v

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as e:
            raise AttributeError(key) from e

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = self._wrap(value)


class Config(DotDict):
    """Configuracion del proyecto. Resuelve rutas absolutas y backend de torch."""

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Config":
        root = project_root()
        path = Path(path) if path else root / "configs" / "default.yaml"
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        cfg = cls(raw)
        cfg._root = root
        cfg._resolve_paths()
        cfg["device"] = resolve_device(cfg.train.device)
        return cfg

    # -- helpers ----------------------------------------------------------- #
    def _resolve_paths(self) -> None:
        """Convierte rutas relativas en absolutas (bajo la raiz) y las crea."""
        resolved = {}
        for key, rel in self.paths.items():
            abs_path = ensure_dir(self._root / rel)
            resolved[key] = abs_path
        self["paths"] = DotDict(resolved)

    @property
    def n_nodes(self) -> int:
        return len(self.data.countries)

    @property
    def sector_names(self) -> list[str]:
        return list(self.data.sectors.keys())

    @property
    def n_sectors(self) -> int:
        return len(self.data.sectors)

    def to_dict(self) -> dict:
        """Vuelca a dict plano serializable (rutas como str)."""

        def _unwrap(v: Any) -> Any:
            if isinstance(v, Path):
                return str(v)
            if isinstance(v, dict):
                return {k: _unwrap(x) for k, x in v.items() if not k.startswith("_")}
            if isinstance(v, list):
                return [_unwrap(x) for x in v]
            return v

        return _unwrap({k: v for k, v in self.items() if not k.startswith("_")})
