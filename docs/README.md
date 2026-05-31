# Documentación del TFM

Entregables académicos del proyecto, además del sistema de software (`src/tgflow`).

## Memoria — `memoria/`
- **`memoria.pdf`** — documento del TFM (21 páginas): portada, resumen, introducción,
  estado del arte, datos, metodología, diseño experimental, resultados (con figuras y
  tablas reales), discusión, conclusiones, bibliografía y apéndice de reproducibilidad.
- **`memoria.tex`** — fuente LaTeX. Recompilar:
  ```bash
  cd docs/memoria && pdflatex memoria.tex && pdflatex memoria.tex
  ```
  Las figuras se toman de `reports/figures/` (generar antes con `make all`).

## Presentación de defensa — `slides/`
- **`defensa_TFM.pptx`** — 17 diapositivas (15-20 min), editable.
- **`defensa_TFM.pdf`** — la misma presentación en PDF (para proyectar sin PowerPoint).
- **`build_slides.js`** — script (pptxgenjs) que genera el `.pptx`. Regenerar:
  ```bash
  cd docs/slides && npm install && node build_slides.js
  ```

Guion de la presentación (≈1 min/slide):
1. Portada · 2. Problema/motivación · 3. Pregunta y objetivos · 4. Contribuciones ·
5. Datos híbridos · 6. Red marítima · 7. Grafo temporal y acoplamiento ·
8. TGCN (GConvGRU) · 9. Simulador AIS · 10. Resultados: predicción ·
11. Resultados: detección (ROC-AUC 0,94) · 12. Fragilidad y exposición ·
13. Riesgo de cascada · 14. Caso semiconductores · 15. Conclusiones ·
16. Limitaciones y trabajo futuro · 17. Cierre.

> Ambos documentos consumen las figuras de `reports/figures/`. Si cambias el pipeline,
> ejecuta `make all` para regenerar las figuras y luego recompila memoria/slides.
