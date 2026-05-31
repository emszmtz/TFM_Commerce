#!/usr/bin/env python
"""03 - Entrena y evalua el TGCN frente a los baselines, con ablacion de la señal AIS."""
from tgflow.config import Config
from tgflow.pipeline import run_forecast

if __name__ == "__main__":
    run_forecast(Config.load())
