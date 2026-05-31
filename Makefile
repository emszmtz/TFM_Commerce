# ============================================================
#  TFM - Modelos de grafos temporales para el riesgo de
#  disrupcion en cadenas de suministro globales
# ============================================================
PY := .venv/bin/python
TGFLOW := .venv/bin/tgflow

.PHONY: help setup data graph forecast anomaly risk report all test clean clean-data

help:           ## Muestra esta ayuda
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	 awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

setup:          ## Crea el entorno virtual e instala el paquete
	python3.12 -m venv .venv || python3 -m venv .venv
	$(PY) -m pip install --upgrade pip -q
	$(PY) -m pip install -e ".[dev]" -q
	@echo "Entorno listo. Ejecuta 'make all'."

data:           ## Construye el panel comercial + simulador AIS
	$(TGFLOW) data

graph:          ## Ensambla el grafo temporal (nodos/aristas/features)
	$(TGFLOW) graph

forecast:       ## Entrena y evalua TGCN vs baselines (+ ablacion)
	$(TGFLOW) forecast

anomaly:        ## Deteccion de anomalias (maritima + flujo)
	$(TGFLOW) anomaly

risk:           ## Fragilidad, exposicion a chokepoints y cascada
	$(TGFLOW) risk

report:         ## Regenera el informe HTML
	$(TGFLOW) report

all:            ## Pipeline completo de extremo a extremo + informe
	$(TGFLOW) all

test:           ## Ejecuta los tests
	$(PY) -m pytest

clean:          ## Borra artefactos y figuras (conserva datos crudos)
	rm -rf artifacts reports/figures/*.png reports/results/*.json reports/report.html
	find . -name __pycache__ -type d -prune -exec rm -rf {} +

clean-data:     ## Borra ademas los datos procesados y la cache
	rm -rf data/processed/* data/raw/*
