"""Cliente HTTP minimalista con reintentos y backoff para las APIs publicas."""
from __future__ import annotations

import time
from typing import Any

import requests

from ..utils import get_logger

_log = get_logger("tgflow.http")


def get_json(
    url: str,
    params: dict | None = None,
    headers: dict | None = None,
    timeout: int = 30,
    retries: int = 3,
    backoff: float = 1.5,
) -> Any | None:
    """GET con reintentos. Devuelve el JSON parseado o None si falla todo."""
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, params=params, headers=headers, timeout=timeout)
            if resp.status_code == 200:
                return resp.json()
            # 429/5xx: merece reintento; 4xx (salvo 429): no.
            if resp.status_code != 429 and 400 <= resp.status_code < 500:
                _log.warning("HTTP %s en %s (sin reintento)", resp.status_code, url)
                return None
            last_err = RuntimeError(f"HTTP {resp.status_code}")
        except (requests.RequestException, ValueError) as e:
            last_err = e
        if attempt < retries:
            sleep = backoff**attempt
            _log.info("reintento %d/%d en %.1fs (%s)", attempt, retries, sleep, last_err)
            time.sleep(sleep)
    _log.warning("fallo definitivo GET %s: %s", url, last_err)
    return None
