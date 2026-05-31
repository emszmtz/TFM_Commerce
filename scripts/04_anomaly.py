#!/usr/bin/env python
"""04 - Deteccion de anomalias: chokepoints maritimos (AIS) y flujos de comercio."""
from tgflow.config import Config
from tgflow.pipeline import run_anomaly

if __name__ == "__main__":
    run_anomaly(Config.load())
