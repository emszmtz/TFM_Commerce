# Modelos de grafos temporales para la detección de anomalías y el riesgo de disrupción en cadenas de suministro globales

> **TFM — Comercio, logística y supply chain.**
> Sistema completo y reproducible que combina **flujos comerciales** (país × producto),
> **tráfico marítimo (AIS)**, **chokepoints** y **rutas** para cuantificar la
> **fragilidad logística**, la **exposición a cuellos de botella**, las **anomalías de
> flujo** y el **riesgo de disrupción sectorial**, mediante **Temporal Graph Neural
> Networks**, **detección de anomalías** y **modelos espaciotemporales**.

El sistema mapea el riesgo **por sector / país / commodity** (no por empresa concreta),
que es el nivel de agregación correcto y robusto para este tipo de datos.

---

## 1. Idea y tesis

La economía real deja huella en los **flujos comerciales** y en el **tráfico marítimo**.
Cuando un chokepoint se bloquea (Canal de Suez, Mar Rojo, Panamá, Ormuz…), la disrupción
se propaga por la red de comercio y golpea a sectores y países con distinta intensidad
según su **exposición a rutas** y su **dependencia de proveedores**.

Este proyecto construye un **gemelo digital** simplificado de ese sistema y demuestra que:

1. La **señal AIS** (congestión/tránsitos por chokepoint) permite **detectar
   disrupciones** con alta fiabilidad (**ROC-AUC ≈ 0.94**, 6/7 eventos reales).
2. Un **Temporal GNN** sobre el grafo de comercio predice los **cambios** de flujo mejor
   que los baselines naïve (**MASE ≈ 0.82** frente a 1.0 de la persistencia).
3. El análisis de **grafo + cascada** identifica **fragilidad estructural**: qué países
   dependen de qué chokepoints, qué proveedores son sistémicos y qué sectores sufrirían
   más ante cada escenario de disrupción (p. ej. el cierre del estrecho de Taiwán golpea
   sobre todo a **semiconductores**).

---

## 2. Enfoque de datos: híbrido (real + simulado)

| Capa | Fuente | Rol |
|---|---|---|
| **Macro** (PIB, población) | **Banco Mundial** (API real, sin clave, con caché) | Calibra el modelo gravitatorio |
| **Flujos comerciales** | **Modelo gravitatorio estructural** calibrado con macro real (+ cliente **UN Comtrade** real opcional con `COMTRADE_KEY`) | Panel mensual país×país×sector |
| **Tráfico marítimo (AIS)** | **Simulador** de tránsitos por chokepoint con **shocks reales etiquetados** | Ground-truth de anomalías |
| **Geografía** | Red de waypoints oceánicos + 11 chokepoints + puertos | Enrutamiento y exposición |

**Por qué híbrido.** El comercio real desagregado por par de países, sector y mes con
ground-truth de anomalías no existe de forma abierta y limpia. El modelo gravitatorio
(estándar en economía internacional) genera un panel **realista y reproducible** anclado
a **PIB real**, y el simulador AIS aporta **anomalías con etiqueta conocida** —
indispensable para *evaluar* la detección. El cliente de Comtrade está implementado y
se activa si hay clave; si no, el sistema degrada con elegancia y sigue siendo 100%
reproducible.

> Los eventos de disrupción simulados son **reales**: Ever Given (Suez, 2021), congestión
> y sequía de Panamá (2021/2023), crisis del Mar Rojo (Bab-el-Mandeb, 2023-24), tensiones
> en Ormuz (2019), corredor del Bósforo (2022), cierres COVID (2020).

---

## 3. Arquitectura

```
                 Banco Mundial (PIB real)        eventos de disrupción reales
                          │                                   │
                          ▼                                   ▼
   data/gravity.py  ──►  TradePanel  ──────────►  data/ais.py (simulador AIS)
   (flujos i→j×sector×mes)   │                     (tránsitos, congestión, labels)
                             │                                   │
                             └───────────►  graph/temporal.py  ◄─┘
                                            • acoplamiento marítimo→comercio
                                            • features de nodo (export/import + AIS)
                                            • adyacencias normalizadas
                                            • etiquetas de anomalía (nodo/arista)
                                                       │
                 ┌─────────────────────────────────────┼───────────────────────────┐
                 ▼                                       ▼                           ▼
        graph/dataset.py                          models/ (TGCN)               risk/
   (ventanas, splits temporales,            layers.py  DenseGCN+GConvGRU   fragility.py  exposición/HHI/centralidad
    escalado sin fuga)                       tgnn.py   TGCN desde cero      cascade.py    propagación de shocks
                 │                            baselines.py  GRU/MLP/GCN/…    analysis.py   escenarios
                 ▼                                       │
            train.py ──► evaluate.py (forecast + ablación)
                 │                                       │
                 └──────────────► anomaly.py ◄───────────┘
                       (detección marítima + flujo, vs ground-truth)
                                       │
                                       ▼
                         viz/ (figuras + informe HTML)
```

### Modelo TGNN (implementado desde cero, PyTorch puro)
- **`DenseGCNLayer`**: convolución de grafo densa multi-salto (estilo Chebyshev) sobre
  adyacencia normalizada. Densa porque N≈37 nodos → evita `torch-scatter`/`torch-sparse`.
- **`GConvGRUCell`**: GRU cuyas puertas son convoluciones de grafo (Seo et al., 2018) →
  integra estructura **espacial** en cada paso **temporal**.
- **`TGCN`**: pila de celdas GConvGRU + cabeza de regresión por nodo.

---

## 4. Metodología (resumida)

- **Modelo gravitatorio**: `flujo_ij ~ PIB_i^α · PIB_j^β / dist_ij^γ`, con matrices de
  **especialización** exportadora/importadora por sector (p. ej. Arabia→energía,
  Taiwán/Corea→semiconductores, Alemania/Japón→automoción, Irlanda→farma), estacionalidad,
  tendencia (vía PIB anual real, incluye la caída de 2020) y ruido **AR(1)**.
- **Enrutamiento marítimo**: el océano es un grafo de cuencas y chokepoints; la ruta
  dominante entre dos países es el **camino de mínima distancia** (Dijkstra). Bajo un
  cierre severo el tráfico se **reenruta** (Asia–Europa por el Cabo de Buena Esperanza).
- **Acoplamiento marítimo→comercio**: la disrupción de un chokepoint reduce el comercio
  de las rutas que lo cruzan (más en sectores poco sustituibles) y genera el ground-truth
  de **anomalías de flujo**.
- **Predicción**: se predice el **incremento** mensual de exportaciones por país y sector
  (predecir el *nivel* es trivial por la altísima persistencia del comercio en log).
- **Detección de anomalías**: detector **robusto** (z global de mediana/MAD) sobre las
  señales **observables** (tránsitos, utilización) — el *estado* de disrupción.
- **Riesgo**: exposición a chokepoints, **HHI** de proveedores, **centralidad** de red y
  **cascada** de disrupción (difusión amortiguada tipo input-output).

---

## 5. Resultados principales

Periodo de test: **2023-09 … 2024-12** (incluye sequía de Panamá y crisis del Mar Rojo).

### Predicción de incrementos de flujo (TGCN vs baselines)
| Modelo | MAE (log) | MASE | sMAPE |
|---|---:|---:|---:|
| **TGCN** | **0.050** | **0.82** | 5.0 % |
| GRU / MLP / GCN estático | ≈ 0.051 | ≈ 0.83 | ≈ 5.1 % |
| Persistencia | 0.061 | 1.00 | 6.1 % |
| Naïve estacional | 0.112 | 1.83 | 11 % |
| Media histórica | 0.318 | 5.19 | 31 % |

→ Los modelos profundos **baten claramente a los baselines naïve**. Entre ellos el
rendimiento es similar: la señal predecible es esencialmente **estacional/autorregresiva**
y todos la capturan (hallazgo honesto y esperable en series de comercio muy suaves).

### Detección de disrupciones marítimas (ground-truth de shocks)
| Detector | PR-AUC | ROC-AUC | F1 | P@k |
|---|---:|---:|---:|---:|
| **z robusto global (propuesto)** | **0.33** | **0.94** | **0.52** | 0.33 |
| Baseline utilización | 0.31 | 0.76 | 0.49 | 0.46 |

→ **6/7 eventos** detectados. La anomalía de **flujo de arista** (propagación al comercio)
es más ruidosa: **ROC-AUC ≈ 0.64** — la disrupción es visible en el comercio pero como
señal *aguas abajo*.

### Riesgo de disrupción (exposición + cascada)
- **Exposición a chokepoints**: el Golfo depende casi por completo de **Ormuz**
  (ARE 87 %, IRN 85 %, QAT 82 %); India/Arabia, del **Suez**.
- **Escenario Crisis del Mar Rojo**: **≈ 33 % del comercio en riesgo**, con
  **amplificación ≈ 2.2×** por efectos de red (cascada).
- **Estrecho de Taiwán / caída de Taiwán**: el sector más golpeado es
  **electronics_semicon** — coherente con la realidad de los semiconductores.
- **Centralidad sistémica**: CHN > USA > JPN > KOR > DEU.

> El informe completo con todas las figuras se genera en
> [`reports/report.html`](reports/report.html). La **memoria** del TFM está en
> [`docs/memoria/memoria.pdf`](docs/memoria/memoria.pdf) y la **presentación de
> defensa** en [`docs/slides/defensa_TFM.pptx`](docs/slides/defensa_TFM.pptx)
> (ver [`docs/README.md`](docs/README.md)).

---

## 6. Instalación y ejecución

Requiere **Python 3.12** (recomendado; PyTorch tiene wheels estables). Hay red opcional
para descargar datos reales del Banco Mundial (con caché; si no hay red, hay *fallback*).

```bash
make setup        # crea .venv (python3.12) e instala el paquete
make all          # pipeline completo de extremo a extremo (~25 s en Apple Silicon/MPS)
open reports/report.html
```

Por etapas (cada una persiste sus artefactos):

```bash
make data       # panel comercial + simulador AIS      ->  tgflow data
make graph      # grafo temporal                        ->  tgflow graph
make forecast   # TGCN vs baselines + ablación AIS       ->  tgflow forecast
make anomaly    # detección de anomalías                 ->  tgflow anomaly
make risk       # fragilidad, exposición y cascada       ->  tgflow risk
make report     # informe HTML + figuras                 ->  tgflow report
make test       # 26 tests (pytest)
```

Datos reales de **UN Comtrade** (opcional): `export COMTRADE_KEY=tu_clave` antes de
`make data` — el sistema usará las cuotas sectoriales reales para calibrar.

---

## 7. Estructura del proyecto

```
configs/default.yaml      Configuración central (datos, simulador, modelo, riesgo)
src/tgflow/
  config.py  utils.py     Configuración y utilidades (semilla, geodesia, IO)
  data/
    geo.py                Chokepoints, red marítima y enrutamiento (Dijkstra)
    worldbank.py          Cliente Banco Mundial (PIB real, caché)
    comtrade.py           Cliente UN Comtrade (real, opcional)
    gravity.py            Modelo gravitatorio del comercio
    ais.py                Simulador AIS con shocks etiquetados
    panel.py              Estructura TradePanel
  graph/
    temporal.py           Acoplamiento marítimo→comercio + tensores del grafo
    dataset.py            Ventanas, splits temporales, escalado sin fuga
  models/
    layers.py             DenseGCN + GConvGRU
    tgnn.py               TGCN (desde cero)
    baselines.py          GRU, MLP, GCN estático, analíticos
  train.py  evaluate.py   Entrenamiento, métricas, ablaciones
  anomaly.py              Detección de anomalías + evaluación
  risk/                   Fragilidad, exposición, centralidad, cascada
  viz/                    Figuras + informe HTML
  pipeline.py  cli.py     Orquestación y CLI `tgflow`
scripts/                  Scripts numerados 01..06
tests/                    26 tests (pytest)
docs/
  memoria/memoria.pdf     Memoria del TFM (LaTeX -> PDF, 21 págs)
  slides/defensa_TFM.pptx Presentación de defensa (17 slides) + .pdf
```

---

## 8. Reproducibilidad y honestidad científica

- Una sola **semilla** (`configs/default.yaml`) gobierna todo; el pipeline es determinista.
- **Sin fuga temporal**: splits cronológicos; el escalado se ajusta solo en *train*.
- **AIS como indicador adelantado** (nowcasting): la congestión se observa en tiempo real
  mientras el comercio se publica con retraso; la feature AIS se adelanta un mes **sin**
  filtrar valores de comercio futuros.
- **Limitaciones declaradas**: (i) el grafo no supera de forma marcada a modelos por-nodo
  en el *forecast* agregado, porque las features por nodo ya capturan casi toda la señal;
  el valor del grafo y del AIS se concentra en la **detección** y el **riesgo estructural**;
  (ii) los flujos son sintéticos (gravitatorios) salvo calibración real — apropiado para
  *demostrar y evaluar* la metodología con ground-truth controlado.

---

## 9. Cómo defenderlo

- **Contribución**: un marco end-to-end que une **comercio + AIS + grafos temporales**
  para medir **fragilidad y riesgo de disrupción** por sector/país/commodity.
- **Rigor**: baselines, ablaciones, métricas estándar (MASE, PR/ROC-AUC), tests, ground-truth.
- **Resultados accionables**: rankings de exposición a chokepoints, proveedores sistémicos
  y escenarios de cascada con sectores afectados.
- **Sentido económico**: los resultados reproducen patrones reales (dependencia del Golfo
  de Ormuz, vulnerabilidad de semiconductores a Taiwán, impacto del Mar Rojo).

*Generado como sistema base para el TFM. Licencia MIT.*
