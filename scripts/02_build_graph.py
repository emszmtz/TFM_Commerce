#!/usr/bin/env python
"""02 - Ensambla el grafo temporal (acoplamiento maritimo, features, adyacencias)."""
from tgflow.config import Config
from tgflow.pipeline import run_graph

if __name__ == "__main__":
    run_graph(Config.load())
