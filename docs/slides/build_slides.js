// Genera las slides de defensa del TFM con pptxgenjs.
// Paleta coherente con la memoria/informe. Figuras desde reports/figures.
const pptxgen = require("pptxgenjs");
const path = require("path");

const FIG = path.resolve(__dirname, "../../reports/figures");
const fig = (n) => path.join(FIG, n);

// --- paleta ---
const NAVY = "2E4057", TEAL = "00798C", CORAL = "D1495B", GOLD = "EDAE49";
const LIGHT = "F4F7F9", INK = "1D2733", MUTED = "67757F", WHITE = "FFFFFF", CARD = "FFFFFF";
const HF = "Georgia", BF = "Calibri";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";        // 13.33 x 7.5"
pres.author = "TFM - Comercio, logistica y supply chain";
pres.title = "Grafos temporales y riesgo de disrupcion en supply chains";
const W = 13.33, H = 7.5, M = 0.6;

const shadow = () => ({ type: "outer", color: "000000", blur: 7, offset: 3, angle: 135, opacity: 0.16 });

// --- helpers ---
function titleBar(slide, title, kicker) {
  slide.addShape(pres.shapes.RECTANGLE, { x: M, y: 0.55, w: 0.26, h: 0.26, fill: { color: GOLD } });
  if (kicker)
    slide.addText(kicker.toUpperCase(), { x: M + 0.4, y: 0.42, w: W - 2 * M, h: 0.3, fontFace: BF, fontSize: 11, color: TEAL, bold: true, charSpacing: 2, margin: 0 });
  slide.addText(title, { x: M + 0.4, y: kicker ? 0.7 : 0.5, w: W - 2 * M - 0.4, h: 0.85, fontFace: HF, fontSize: 27, bold: true, color: NAVY, margin: 0, valign: "top" });
}
function footer(slide, n) {
  slide.addText("TFM · Modelos de grafos temporales para el riesgo de disrupción en supply chains", { x: M, y: H - 0.45, w: 10.5, h: 0.3, fontFace: BF, fontSize: 9, color: MUTED, margin: 0 });
  slide.addText(String(n), { x: W - 1.1, y: H - 0.45, w: 0.5, h: 0.3, fontFace: BF, fontSize: 9, color: MUTED, align: "right", margin: 0 });
}
function statCard(slide, x, y, w, big, label, color) {
  const h = 1.5;
  slide.addShape(pres.shapes.RECTANGLE, { x, y, w, h, fill: { color: color }, shadow: shadow() });
  slide.addText(big, { x: x + 0.1, y: y + 0.18, w: w - 0.2, h: 0.75, fontFace: HF, fontSize: 34, bold: true, color: WHITE, align: "center", margin: 0 });
  slide.addText(label, { x: x + 0.12, y: y + 0.95, w: w - 0.24, h: 0.48, fontFace: BF, fontSize: 11.5, color: WHITE, align: "center", valign: "top", margin: 0, fit: "shrink" });
}
function imageContain(slide, file, x, y, w, h) {
  slide.addImage({ path: fig(file), x, y, w, h, sizing: { type: "contain", w, h } });
}
function bullets(slide, items, x, y, w, h, opts = {}) {
  const runs = items.map((it, i) => {
    const isObj = typeof it === "object";
    return {
      text: isObj ? it.t : it,
      options: { bullet: { code: "2022", indent: 14 }, breakLine: true, fontFace: BF,
        fontSize: opts.fontSize || 15, color: opts.color || INK, bold: isObj && it.b,
        paraSpaceAfter: opts.gap != null ? opts.gap : 9, indentLevel: isObj && it.sub ? 1 : 0 },
    };
  });
  slide.addText(runs, { x, y, w, h, valign: "top", margin: 0, fit: "shrink" });
}
function darkSlide() {
  const s = pres.addSlide();
  s.background = { color: NAVY };
  return s;
}
function contentSlide(title, kicker, n) {
  const s = pres.addSlide();
  s.background = { color: LIGHT };
  titleBar(s, title, kicker);
  footer(s, n);
  return s;
}

// =========================================================
// 1 · PORTADA
// =========================================================
{
  const s = darkSlide();
  s.addShape(pres.shapes.RECTANGLE, { x: 0, y: 0, w: W, h: 0.18, fill: { color: GOLD } });
  s.addShape(pres.shapes.RECTANGLE, { x: 0, y: H - 0.18, w: W, h: 0.18, fill: { color: TEAL } });
  s.addText("TRABAJO DE FIN DE MÁSTER · CIENCIA DE DATOS E IA", { x: 1, y: 1.45, w: W - 2, h: 0.4, fontFace: BF, fontSize: 13, color: GOLD, bold: true, align: "center", charSpacing: 2 });
  s.addText("Modelos de grafos temporales para la detección de anomalías y el riesgo de disrupción en cadenas de suministro globales",
    { x: 1.1, y: 2.05, w: W - 2.2, h: 2.4, fontFace: HF, fontSize: 33, bold: true, color: WHITE, align: "center", valign: "middle" });
  s.addText("Comercio  ·  Tráfico marítimo (AIS)  ·  Temporal GNN  ·  Detección de anomalías  ·  Riesgo",
    { x: 1, y: 4.7, w: W - 2, h: 0.5, fontFace: BF, fontSize: 15, italic: true, color: "CADCFC", align: "center" });
  s.addText("Sistema reproducible  ·  paquete tgflow  ·  make all", { x: 1, y: 6.2, w: W - 2, h: 0.4, fontFace: BF, fontSize: 12, color: "9FB3C8", align: "center" });
}

// =========================================================
// 2 · PROBLEMA
// =========================================================
{
  const s = contentSlide("El comercio mundial depende de unos pocos cuellos de botella", "Motivación", 2);
  bullets(s, [
    { t: "≈ 23 billones $/año de mercancías viajan por mar a través de un puñado de chokepoints (Suez, Panamá, Ormuz, Malaca, Bab-el-Mandeb…).", b: false },
    "Un bloqueo local NO es local: se propaga por la red de dependencias y golpea a sectores y países a varios saltos de distancia.",
    "Ever Given (Suez, 2021): >400 buques retenidos. Crisis del Mar Rojo (2023-24): desvío Asia–Europa por el Cabo, +semanas de tránsito y fletes.",
    "Estructura común: shock local en infraestructura crítica → propagación por una red logística y económica.",
  ], M, 1.7, 6.7, 4.6, { fontSize: 15.5, gap: 14 });
  imageContain(s, "01_mapa_chokepoints.png", 7.5, 1.9, 5.5, 3.6);
  s.addText("→ Capturar nodos, aristas, rutas y dinámica temporal es justo para lo que sirven los grafos temporales.",
    { x: 7.5, y: 5.6, w: 5.5, h: 0.7, fontFace: BF, fontSize: 12.5, italic: true, color: TEAL, align: "center" });
}

// =========================================================
// 3 · PREGUNTA + OBJETIVOS
// =========================================================
{
  const s = contentSlide("Pregunta de investigación y objetivos", "Planteamiento", 3);
  s.addShape(pres.shapes.RECTANGLE, { x: M, y: 1.7, w: W - 2 * M, h: 1.0, fill: { color: NAVY }, shadow: shadow() });
  s.addText("¿Pueden los grafos temporales y la señal AIS cuantificar la fragilidad logística y el riesgo de disrupción por sector, país y commodity?",
    { x: M + 0.3, y: 1.7, w: W - 2 * M - 0.6, h: 1.0, fontFace: HF, fontSize: 17, italic: true, color: WHITE, valign: "middle", margin: 0 });
  const ob = [
    ["O1", "Modelar el comercio como grafo temporal y la red marítima con enrutamiento por chokepoints."],
    ["O2", "Implementar una Temporal GNN para predecir flujos y compararla con baselines y ablaciones."],
    ["O3", "Detectar disrupciones desde la señal AIS y evaluarlas frente a un ground-truth de eventos reales."],
    ["O4", "Cuantificar el riesgo estructural: exposición, concentración, centralidad y cascada."],
  ];
  ob.forEach((o, i) => {
    const x = M + (i % 2) * (6.06 + 0.25), y = 3.05 + Math.floor(i / 2) * 1.75;
    s.addShape(pres.shapes.RECTANGLE, { x, y, w: 6.06, h: 1.55, fill: { color: CARD }, shadow: shadow() });
    s.addShape(pres.shapes.RECTANGLE, { x, y, w: 0.12, h: 1.55, fill: { color: TEAL } });
    s.addText(o[0], { x: x + 0.3, y: y + 0.18, w: 1.0, h: 0.7, fontFace: HF, fontSize: 26, bold: true, color: CORAL, margin: 0 });
    s.addText(o[1], { x: x + 1.35, y: y + 0.2, w: 4.5, h: 1.2, fontFace: BF, fontSize: 13.5, color: INK, valign: "middle", margin: 0 });
  });
}

// =========================================================
// 4 · CONTRIBUCIONES
// =========================================================
{
  const s = contentSlide("Contribuciones", "Aportaciones", 4);
  const c = [
    ["Marco end-to-end", "Une comercio + AIS + grafos temporales en un pipeline reproducible y modular (tgflow)."],
    ["Datos híbridos", "Macro real + modelo gravitatorio + simulador AIS con shocks etiquetados → evaluación cuantitativa de la detección."],
    ["TGNN desde cero", "GConvGRU en PyTorch puro (adyacencia densa), con banco de baselines y ablaciones."],
    ["Módulo de riesgo", "Exposición, HHI, centralidad y cascada → resultados accionables y económicamente coherentes."],
  ];
  c.forEach((o, i) => {
    const x = M + (i % 2) * (6.06 + 0.25), y = 1.85 + Math.floor(i / 2) * 2.35;
    s.addShape(pres.shapes.RECTANGLE, { x, y, w: 6.06, h: 2.1, fill: { color: CARD }, shadow: shadow() });
    s.addShape(pres.shapes.RECTANGLE, { x, y, w: 6.06, h: 0.12, fill: { color: [TEAL, CORAL, GOLD, NAVY][i] } });
    s.addText(o[0], { x: x + 0.35, y: y + 0.32, w: 5.4, h: 0.5, fontFace: HF, fontSize: 19, bold: true, color: NAVY, margin: 0 });
    s.addText(o[1], { x: x + 0.35, y: y + 0.95, w: 5.4, h: 1.0, fontFace: BF, fontSize: 13.5, color: INK, valign: "top", margin: 0 });
  });
}

// =========================================================
// 5 · DATOS HIBRIDOS
// =========================================================
{
  const s = contentSlide("Enfoque de datos: híbrido (real + simulado)", "Datos y dominio", 5);
  const rows = [
    [{ text: "Capa", options: { bold: true, color: WHITE, fill: { color: NAVY } } },
     { text: "Fuente", options: { bold: true, color: WHITE, fill: { color: NAVY } } },
     { text: "Rol", options: { bold: true, color: WHITE, fill: { color: NAVY } } }],
    ["Macro (PIB, población)", "Banco Mundial (API real)", "Calibra el modelo gravitatorio"],
    ["Flujos comerciales", "Gravitatorio (+ Comtrade opc.)", "Panel país×país×sector×mes"],
    ["Tráfico marítimo", "Simulador AIS", "Tránsitos, congestión y etiquetas de shock"],
    ["Geografía", "Waypoints + 11 chokepoints", "Enrutamiento y exposición"],
  ];
  s.addTable(rows, { x: M, y: 1.75, w: 7.3, colW: [2.1, 2.6, 2.6], rowH: 0.5, fontFace: BF, fontSize: 12.5, color: INK, border: { pt: 0.5, color: "D6DDE3" }, valign: "middle", fill: { color: WHITE } });
  s.addShape(pres.shapes.RECTANGLE, { x: 8.2, y: 1.75, w: 4.5, h: 3.7, fill: { color: "EAF1F4" }, shadow: shadow() });
  s.addText("¿Por qué híbrido?", { x: 8.45, y: 1.95, w: 4.0, h: 0.4, fontFace: HF, fontSize: 16, bold: true, color: TEAL, margin: 0 });
  bullets(s, [
    "No existe abierto un panel desagregado con ground-truth de anomalías.",
    "El gravitatorio (estándar en economía) genera un panel realista anclado a PIB real.",
    "El simulador aporta anomalías con etiqueta conocida → poder evaluar la detección.",
    "Comtrade real opcional con COMTRADE_KEY; si no, 100% reproducible.",
  ], 8.45, 2.5, 4.05, 2.9, { fontSize: 12.5, gap: 8 });
  s.addText("7 eventos de disrupción reales etiquetados: Ever Given · sequía de Panamá · crisis del Mar Rojo · Ormuz · Bósforo · COVID.",
    { x: M, y: 6.0, w: 12.1, h: 0.6, fontFace: BF, fontSize: 13, italic: true, color: NAVY, align: "center" });
}

// =========================================================
// 6 · SISTEMA MARITIMO
// =========================================================
{
  const s = contentSlide("Red marítima: rutas, chokepoints y reenrutamiento", "Metodología I", 6);
  imageContain(s, "01_mapa_chokepoints.png", M, 1.6, 8.6, 5.2);
  bullets(s, [
    { t: "Océano = grafo de cuencas + 11 chokepoints.", b: true },
    "Ruta dominante = camino de mínima distancia (Dijkstra, gran círculo).",
    { t: "Cierre severo → reenrutamiento.", b: true },
    "Asia–Europa pasa de Suez al Cabo de Buena Esperanza (+distancia, +coste).",
    "Esto reproduce el encarecimiento real de las disrupciones.",
  ], 9.4, 1.9, 3.5, 4.6, { fontSize: 13.5, gap: 12 });
}

// =========================================================
// 7 · METODOLOGIA: grafo temporal + acoplamiento
// =========================================================
{
  const s = contentSlide("Grafo temporal y acoplamiento marítimo→comercio", "Metodología II", 7);
  bullets(s, [
    { t: "Snapshot mensual del grafo:", b: true },
    { t: "Nodos = países; features = export/import por sector + congestión AIS.", sub: true },
    { t: "Aristas = flujos; adyacencia normalizada Â = D^-1/2 (A+I) D^-1/2.", sub: true },
    { t: "Acoplamiento:", b: true },
    { t: "la disrupción de un chokepoint reduce el comercio de sus rutas (más en sectores poco sustituibles).", sub: true },
    { t: "AIS como indicador ADELANTADO (nowcasting):", b: true },
    { t: "la congestión se observa en tiempo real; el comercio se publica con 1-2 meses de retraso.", sub: true },
  ], M, 1.75, 7.0, 5.0, { fontSize: 14.5, gap: 9 });
  imageContain(s, "02_comercio_mundial.png", 7.7, 2.9, 5.4, 2.3);
  s.addText("El panel comercial mensual (calibrado con PIB real) es la base de los snapshots del grafo.",
    { x: 7.7, y: 5.3, w: 5.4, h: 0.8, fontFace: BF, fontSize: 12.5, italic: true, color: MUTED, align: "center", margin: 0 });
}

// =========================================================
// 8 · TGCN
// =========================================================
{
  const s = contentSlide("Temporal GNN (GConvGRU, implementada desde cero)", "Metodología III", 8);
  bullets(s, [
    { t: "Procesa una ventana de 12 snapshots del grafo.", b: true },
    "En cada paso, una celda GConvGRU: las puertas de la GRU son convoluciones de grafo → integra estructura espacial en cada paso temporal.",
    "Cabeza lineal por nodo → exportaciones por sector.",
    { t: "Se predice el INCREMENTO mensual, no el nivel.", b: true },
    "El comercio en log es muy persistente: predecir el nivel es trivial; el reto es el cambio (estacionalidad + disrupciones).",
    "PyTorch puro con adyacencia densa (N≈37): sin torch-scatter/sparse.",
  ], M, 1.75, 7.1, 5.0, { fontSize: 14.5, gap: 11 });
  s.addShape(pres.shapes.RECTANGLE, { x: 8.0, y: 2.0, w: 4.8, h: 3.6, fill: { color: NAVY }, shadow: shadow() });
  s.addText("Celda GConvGRU", { x: 8.2, y: 2.15, w: 4.4, h: 0.4, fontFace: HF, fontSize: 16, bold: true, color: GOLD, margin: 0 });
  s.addText([
    { text: "zₜ = σ( GCN_z([xₜ,hₜ₋₁], Âₜ) )", options: { breakLine: true, fontSize: 13.5 } },
    { text: "rₜ = σ( GCN_r([xₜ,hₜ₋₁], Âₜ) )", options: { breakLine: true, fontSize: 13.5 } },
    { text: "h̃ₜ = tanh( GCN_h([xₜ, rₜ⊙hₜ₋₁], Âₜ) )", options: { breakLine: true, fontSize: 13.5 } },
    { text: "hₜ = (1−zₜ)⊙hₜ₋₁ + zₜ⊙h̃ₜ", options: { fontSize: 13.5 } },
  ], { x: 8.25, y: 2.7, w: 4.4, h: 2.0, fontFace: "Consolas", color: "CADCFC", valign: "top", margin: 0, lineSpacingMultiple: 1.3 });
  s.addText("≈ 128k parámetros · entreno ~7 s (MPS)", { x: 8.2, y: 5.05, w: 4.4, h: 0.4, fontFace: BF, fontSize: 12, italic: true, color: "9FB3C8", margin: 0 });
}

// =========================================================
// 9 · SIMULADOR AIS
// =========================================================
{
  const s = contentSlide("Simulador AIS y eventos de disrupción (ground-truth)", "Datos marítimos", 9);
  imageContain(s, "03_series_maritimas.png", M, 1.6, 8.5, 5.3);
  bullets(s, [
    "Tránsitos semanales por chokepoint, proporcionales al comercio enrutado.",
    "Utilización base calibrada por chokepoint (los grandes operan cerca de su capacidad).",
    { t: "Sombreado = ventanas de eventos reales.", b: true },
    "Señales observables: tránsitos y utilización.",
    "Índice de disrupción = congestión + pérdida de capacidad.",
  ], 9.3, 1.85, 3.6, 4.8, { fontSize: 13, gap: 11 });
}

// =========================================================
// 10 · RESULTADOS FORECAST
// =========================================================
{
  const s = contentSlide("Resultados I — Predicción de flujos", "Resultados", 10);
  const hdr = (t) => ({ text: t, options: { bold: true, color: WHITE, fill: { color: NAVY } } });
  const tgcnCell = (t) => ({ text: t, options: { bold: true, color: NAVY, fill: { color: "D1F7E0" } } });
  const rows = [
    [hdr("Modelo"), hdr("MAE (log)"), hdr("MASE"), hdr("sMAPE %")],
    ["TGCN", "0,050", "0,82", "5,0"].map(tgcnCell),
    ["GRU / MLP / GCN est.", "≈0,051", "≈0,83", "≈5,1"],
    ["Persistencia", "0,061", "1,00", "6,1"],
    ["Naïve estacional", "0,112", "1,83", "11,2"],
    ["Media histórica", "0,318", "5,19", "31,3"],
  ];
  s.addTable(rows, { x: M, y: 1.8, w: 6.6, colW: [2.7, 1.5, 1.2, 1.2], rowH: 0.46, fontFace: BF, fontSize: 12.5, color: INK, border: { pt: 0.5, color: "D6DDE3" }, valign: "middle", fill: { color: WHITE }, align: "center" });
  imageContain(s, "05_comparativa_modelos.png", 7.5, 1.9, 5.4, 2.9);
  s.addShape(pres.shapes.RECTANGLE, { x: M, y: 5.1, w: 12.1, h: 1.5, fill: { color: "EAF1F4" } });
  bullets(s, [
    { t: "Los modelos profundos baten a los baselines naïve (MASE<1 vs 1,83 y 5,19).", b: true },
    "Entre ellos empatan: la señal predecible es estacional/autorregresiva. La ablación AIS es neutra en el forecast agregado (−0,1%) → su valor está en la DETECCIÓN.",
  ], M + 0.25, 5.25, 11.6, 1.3, { fontSize: 13, gap: 7 });
}

// =========================================================
// 11 · DETECCION DE ANOMALIAS
// =========================================================
{
  const s = contentSlide("Resultados II — Detección de disrupciones", "Resultados", 11);
  statCard(s, M, 1.8, 2.7, "0,94", "ROC-AUC detección marítima (AIS)", TEAL);
  statCard(s, M + 2.9, 1.8, 2.7, "6/7", "eventos reales detectados", CORAL);
  imageContain(s, "06_deteccion_maritima.png", M, 3.55, 5.7, 3.0);
  bullets(s, [
    { t: "Detector robusto (z global mediana/MAD) sobre la señal AIS observable.", b: true },
    "Supera con holgura a los baselines (utilización, z causal).",
    { t: "Anomalía de flujo (arista): ROC-AUC 0,64.", b: true },
    "La disrupción se ve en el comercio, pero como señal aguas abajo (más ruidosa).",
    "Evaluado contra el ground-truth de los 7 eventos reales.",
  ], 6.7, 1.85, 6.1, 5.0, { fontSize: 14, gap: 12 });
}

// =========================================================
// 12 · FRAGILIDAD Y EXPOSICION
// =========================================================
{
  const s = contentSlide("Resultados III — Fragilidad y exposición", "Resultados", 12);
  imageContain(s, "07_exposicion_chokepoints.png", M, 1.65, 6.4, 5.1);
  s.addText("El Golfo depende casi por completo del estrecho de Ormuz:", { x: 7.2, y: 1.8, w: 5.6, h: 0.5, fontFace: BF, fontSize: 14, bold: true, color: NAVY, margin: 0 });
  statCard(s, 7.2, 2.4, 1.75, "87%", "ARE → Ormuz", NAVY);
  statCard(s, 9.05, 2.4, 1.75, "85%", "IRN → Ormuz", NAVY);
  statCard(s, 10.9, 2.4, 1.75, "82%", "QAT → Ormuz", NAVY);
  bullets(s, [
    { t: "Suez: SAU 57%, IND 46% del comercio del país.", b: false },
    { t: "Centralidad sistémica: CHN > USA > JPN > KOR > DEU.", b: false },
    { t: "Fragilidad por proveedores (HHI): KOR 0,53, TWN 0,52.", b: false },
    "Patrones que reproducen vulnerabilidades reales.",
  ], 7.2, 4.2, 5.6, 2.4, { fontSize: 13.5, gap: 11 });
}

// =========================================================
// 13 · CASCADA / ESCENARIOS
// =========================================================
{
  const s = contentSlide("Resultados IV — Riesgo de disrupción (cascada)", "Resultados", 13);
  imageContain(s, "08_riesgo_escenarios.png", M, 1.7, 8.3, 5.0);
  statCard(s, 9.2, 1.8, 3.6, "32,6%", "comercio en riesgo · Crisis Mar Rojo", CORAL);
  statCard(s, 9.2, 3.5, 3.6, "2,2×", "amplificación por efectos de red (cascada)", TEAL);
  bullets(s, [
    "Un shock se propaga por la red de dependencias críticas.",
    "Suez 30% · Malaca 28% · Taiwán 9% · Ormuz 6%.",
    "La amplificación mide el efecto de red sobre el impacto directo.",
  ], 9.2, 5.3, 3.6, 1.5, { fontSize: 12, gap: 7 });
}

// =========================================================
// 14 · CASO SEMICONDUCTORES
// =========================================================
{
  const s = contentSlide("Caso de estudio — Semiconductores y Taiwán", "Aplicación", 14);
  s.addText("El cierre del estrecho de Taiwán y, sobre todo, la caída de Taiwán como proveedor, golpean de forma específica al sector de electrónica y semiconductores:",
    { x: M, y: 1.7, w: 12.1, h: 0.8, fontFace: BF, fontSize: 15, color: INK, margin: 0 });
  statCard(s, M, 2.7, 3.0, "0,31", "riesgo semicond. · caída de Taiwán", CORAL);
  statCard(s, M + 3.2, 2.7, 3.0, "0,88", "riesgo semicond. · caída de China", NAVY);
  statCard(s, M + 6.4, 2.7, 3.0, "9,4%", "comercio en riesgo · estrecho Taiwán", TEAL);
  s.addShape(pres.shapes.RECTANGLE, { x: M, y: 4.55, w: 12.1, h: 2.0, fill: { color: "EAF1F4" } });
  bullets(s, [
    { t: "El resultado no se impone a priori: emerge del acoplamiento entre geografía de rutas, especialización sectorial y propagación en cascada.", b: true },
    "Coherente con la concentración geográfica real de la fabricación de semiconductores.",
    "El marco permite cuantificar, por sector/país/commodity, qué disrupciones importan más.",
  ], M + 0.25, 4.7, 11.6, 1.8, { fontSize: 13.5, gap: 9 });
}

// =========================================================
// 15 · CONCLUSIONES (dark)
// =========================================================
{
  const s = darkSlide();
  s.addShape(pres.shapes.RECTANGLE, { x: M, y: 0.55, w: 0.26, h: 0.26, fill: { color: GOLD } });
  s.addText("Conclusiones", { x: M + 0.4, y: 0.5, w: 10, h: 0.8, fontFace: HF, fontSize: 30, bold: true, color: WHITE, margin: 0 });
  const cc = [
    ["0,94", "La señal AIS detecta disrupciones con alta fiabilidad (6/7 eventos).", TEAL],
    ["0,82", "Los modelos espaciotemporales baten a los baselines naïve (MASE).", GOLD],
    ["2,2×", "La cascada revela amplificación de red y riesgo sectorial coherente.", CORAL],
  ];
  cc.forEach((c, i) => {
    const y = 1.7 + i * 1.65;
    s.addShape(pres.shapes.RECTANGLE, { x: M, y, w: 2.2, h: 1.4, fill: { color: c[2] } });
    s.addText(c[0], { x: M, y: y + 0.3, w: 2.2, h: 0.8, fontFace: HF, fontSize: 30, bold: true, color: WHITE, align: "center", margin: 0 });
    s.addText(c[1], { x: M + 2.55, y, w: 9.8, h: 1.4, fontFace: BF, fontSize: 16.5, color: "E8EEF4", valign: "middle", margin: 0 });
  });
  s.addText("Marco end-to-end, reproducible y honesto, que mapea fragilidad y riesgo por sector · país · commodity.",
    { x: M, y: 6.7, w: 12.1, h: 0.5, fontFace: BF, fontSize: 13.5, italic: true, color: GOLD, align: "center" });
}

// =========================================================
// 16 · LIMITACIONES Y TRABAJO FUTURO
// =========================================================
{
  const s = contentSlide("Limitaciones y trabajo futuro", "Discusión", 16);
  s.addShape(pres.shapes.RECTANGLE, { x: M, y: 1.75, w: 6.0, h: 4.7, fill: { color: CARD }, shadow: shadow() });
  s.addShape(pres.shapes.RECTANGLE, { x: M, y: 1.75, w: 6.0, h: 0.12, fill: { color: CORAL } });
  s.addText("Limitaciones (declaradas)", { x: M + 0.3, y: 1.95, w: 5.4, h: 0.5, fontFace: HF, fontSize: 17, bold: true, color: CORAL, margin: 0 });
  bullets(s, [
    "El grafo no supera de forma marcada a modelos por-nodo en el forecast agregado: las features de nodo ya capturan casi toda la señal.",
    "Flujos sintéticos (gravitatorios) salvo calibración real — apropiado para demostrar y evaluar con ground-truth.",
    "Reenrutamiento y cascada son modelos simplificados.",
  ], M + 0.3, 2.55, 5.4, 3.7, { fontSize: 13, gap: 12 });
  s.addShape(pres.shapes.RECTANGLE, { x: 6.95, y: 1.75, w: 6.0, h: 4.7, fill: { color: CARD }, shadow: shadow() });
  s.addShape(pres.shapes.RECTANGLE, { x: 6.95, y: 1.75, w: 6.0, h: 0.12, fill: { color: TEAL } });
  s.addText("Trabajo futuro", { x: 7.25, y: 1.95, w: 5.4, h: 0.5, fontFace: HF, fontSize: 17, bold: true, color: TEAL, margin: 0 });
  bullets(s, [
    "Datos AIS y Comtrade reales a gran escala.",
    "Riesgo a nivel de arista con Temporal GNN de predicción de enlaces.",
    "Propagación con retardo entre socios (donde el grafo daría ventaja diferencial).",
    "Cascada con tablas input-output sectoriales reales.",
  ], 7.25, 2.55, 5.4, 3.7, { fontSize: 13, gap: 12 });
}

// =========================================================
// 17 · GRACIAS
// =========================================================
{
  const s = darkSlide();
  s.addShape(pres.shapes.RECTANGLE, { x: 0, y: 0, w: W, h: 0.18, fill: { color: TEAL } });
  s.addShape(pres.shapes.RECTANGLE, { x: 0, y: H - 0.18, w: W, h: 0.18, fill: { color: GOLD } });
  s.addText("¡Gracias!", { x: 1, y: 2.4, w: W - 2, h: 1.2, fontFace: HF, fontSize: 48, bold: true, color: WHITE, align: "center" });
  s.addText("Preguntas", { x: 1, y: 3.8, w: W - 2, h: 0.6, fontFace: BF, fontSize: 20, italic: true, color: "CADCFC", align: "center" });
  s.addText("Reproducible:  make all  ·  make test (26 tests)  ·  reports/report.html", { x: 1, y: 5.6, w: W - 2, h: 0.5, fontFace: "Consolas", fontSize: 13, color: GOLD, align: "center" });
}

pres.writeFile({ fileName: path.resolve(__dirname, "defensa_TFM.pptx") }).then((f) => console.log("OK:", f));
