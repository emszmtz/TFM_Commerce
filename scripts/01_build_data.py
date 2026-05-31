#!/usr/bin/env python
"""01 - Construye el panel comercial (gravitatorio + PIB real) y el simulador AIS."""
from tgflow.config import Config
from tgflow.pipeline import run_data

if __name__ == "__main__":
    run_data(Config.load())
