"""tgflow - Temporal Graph models para riesgo de disrupcion en supply chains.

Paquete del TFM "Modelos de grafos temporales para la deteccion de anomalias
y el riesgo de disrupcion en cadenas de suministro globales".

Submodulos:
    data    : ingesta (UN Comtrade, Banco Mundial), geografia/chokepoints,
              simulador maritimo (AIS) y construccion del grafo temporal.
    graph   : estructuras del grafo temporal y datasets para PyTorch.
    models  : capas GNN densas, Temporal GNN (TGCN/GConvGRU) y baselines.
    risk    : fragilidad logistica, exposicion a chokepoints y cascada de shocks.
    viz     : figuras para la memoria y generacion del informe.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
