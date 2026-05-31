#!/usr/bin/env python
"""05 - Analisis de riesgo: fragilidad, exposicion a chokepoints y cascada sectorial."""
from tgflow.config import Config
from tgflow.pipeline import run_risk

if __name__ == "__main__":
    run_risk(Config.load())
