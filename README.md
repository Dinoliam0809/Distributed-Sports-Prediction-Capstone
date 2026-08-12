# Predicción Deportiva Distribuida — Capstone de IA Distribuida

Predicción de resultados de partidos de la **NBA** combinando dos técnicas de inteligencia distribuida — **algoritmos genéticos** (selección de features) y **optimización por enjambre de partículas / PSO** (calibración de probabilidades) — con una app web para consultar predicciones.

> Curso: IA Distribuida — ITLA. Proyecto capstone de equipo (2 personas, roles separados: selección de features + modelo / calibración PSO).

## El problema

Dado un partido "Equipo A vs. Equipo B", estimar la **probabilidad de victoria** de cada equipo, cumpliendo restricciones estrictas del proyecto: dataset ≥50,000 filas, ≥10 features (todas construidas solo con información *previa* al partido, sin fuga de datos), split temporal (no aleatorio), y obligación de usar al menos una técnica de IA distribuida real (enjambre, algoritmo genético o aprendizaje federado).

## Dataset

**NBA Database** (Kaggle, `wyattowalsh/basketball`): 65,642 partidos desde 1946. Se filtró a temporada 1979-80 en adelante (desde que existe el triple) y se incluyó *Regular Season* + *Playoffs* para llegar a **50,864 filas** (el mínimo exigido era 50,000 — margen de 864 filas). La tasa base de victoria del equipo local es **60.85%**: ese es el baseline que cualquier modelo debe superar.

## Metodología

1. **Feature engineering anti-leakage:** 16 features candidatas, todas como *diferencia* entre local y visitante (`pts_diff`, `win_rate_diff`, `h2h_diff`, `elo_diff`, etc.), calculadas con ventanas móviles sobre partidos *anteriores* únicamente (`shift(1)` antes de cualquier promedio).
2. **Split temporal:** train 1980–2015, validación 2016–2020, test 2021–2023 (tocado una sola vez, al final).
3. **Selección de features con Algoritmo Genético:** cromosoma binario de 16 bits, fitness = F1 en validación menos penalización por cantidad de features, restricción dura de mínimo 10 features activas. Selección por torneo, cruce de un punto, mutación bit-flip, elitismo. Seleccionó **12 de las 16 features candidatas**.
4. **Modelo base:** regresión logística (elegida por velocidad — el GA la entrena ~1,600 veces).
5. **Calibración con PSO:** ajuste de un calibrador de probabilidades (tipo Platt scaling, parámetros A/B) optimizado por enjambre de partículas, midiendo la mejora con **ECE** (Expected Calibration Error) en vez de solo Brier score, porque ECE mostró una mejora del 92.8% mientras Brier apenas se movió 2.8%.

## Resultados (set de test, 2021–2023)

| Métrica | Valor |
|---|---|
| Accuracy | 63.7% |
| Precision | 0.637 |
| Recall | 0.816 |
| F1-Score | 0.716 |
| ROC-AUC | 0.675 |
| Baseline ("siempre gana el local") | 55.97% |

El modelo supera claramente al baseline ingenuo. La app (`App/`) expone además las 870 combinaciones posibles de enfrentamientos entre los 30 equipos de la NBA con su probabilidad calibrada.

## App de resultados

`App/index.html` es una interfaz estática (HTML/CSS/JS) que consume los JSON en `App/data/` (métricas, predicciones, historial del GA y del PSO, curva de calibración) y muestra gráficas de EDA, del modelo y del proceso de optimización. **Nota:** al abrirse como `file://` puede fallar la carga de los JSON por CORS del navegador — sírvela con un servidor local simple, por ejemplo:

```bash
cd App
python -m http.server 8000
# abrir http://localhost:8000
```

## Estructura del repo

```
Capstone_FinalVersion.ipynb   # Notebook único (GA + modelo + PSO + calibración)
App/                          # App web de resultados
Dataset/                      # CSVs de partidos, equipos, estadísticas
results/                      # Métricas, historial del GA/PSO, curva de calibración
scripts/preparar_datos_app.py # Convierte los resultados del notebook al formato que consume la app
```

## Stack

Python, pandas, scikit-learn (regresión logística), algoritmos genéticos (implementación propia), PSO (implementación propia), HTML/CSS/JS.

## Equipo

Proyecto de 2 personas: selección de features con algoritmo genético + modelo (este repo), y calibración con PSO (integrada en el mismo notebook final). Ver `PLAN.md` y `PLAN_TRABAJO.md` para el reparto de tareas completo.
