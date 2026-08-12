# Contrato de datos App ↔ Modelo

**Regla de división:** el modelo (features, GA, PSO, entrenamiento, calibración) lo construyen Liam y
Derek en Python. La app solo **lee y muestra** lo que ese pipeline produce. La app no calcula nada
del modelo.

---

## Cómo funciona el flujo

```
COLAB (notebooks)          →  DRIVE  →  local  →  INTEGRACIÓN            →  APP
────────────────────          ─────     ─────     ───────────               ───
notebook Liam  (GA)                                                      lee JSON
notebook Derek (PSO)     results/*.csv     scripts/preparar_datos_app.py   y grafica
```

1. Los notebooks de Colab escriben sus CSV en la carpeta compartida de Drive
2. El 4 de agosto se bajan a `Proyecto Final/results/`
3. Se corre `py scripts/preparar_datos_app.py` — convierte todo a JSON
4. La app los lee

**No hay que producir JSON a mano.** Escriban CSV desde el notebook, el script hace el resto.

Mientras un archivo no exista, la app muestra "⏳ esperando datos del modelo" — nunca datos inventados.

> Todos los archivos van en la **misma carpeta** (`results/`), incluido `calibrador.json`.

---

## Archivos que ustedes generan

### 0. `results/probabilidades_val.csv` y `results/probabilidades_test.csv` — Liam → Derek

**Son dos archivos, mismas columnas, conjuntos distintos.** Derek necesita ambos:
calibra el PSO con `val` y **reporta la mejora sobre `test`**. Evaluar sobre el mismo
conjunto con el que se calibró da una mejora optimista que no se sostiene.

| columna | tipo | descripción |
|---|---|---|
| `game_id` | str | identificador del partido |
| `prob_cruda` | float | salida del modelo SIN calibrar, 0-1 |
| `y_real` | int | 1 si ganó el local, 0 si no |

| archivo | conjunto | filas aprox. | uso |
|---|---|---|---|
| `probabilidades_val.csv` | validación | ~6,000 | **ajustar** los parámetros A y B |
| `probabilidades_test.csv` | prueba | ~3,700 | **reportar** ECE/Brier antes vs. después |

### 1. `results/ga_historial.csv` — Liam

Una fila por generación del GA.

| columna | tipo | descripción |
|---|---|---|
| `generacion` | int | 0, 1, 2, … |
| `fitness_mejor` | float | mejor fitness de esa generación |
| `fitness_promedio` | float | promedio de la población |

### 2. `results/features_seleccionadas.json` — Liam

```json
{
  "features_todas": ["win_rate_diff", "pts_diff", "..."],
  "features_activas": ["win_rate_diff", "elo_diff", "..."],
  "fitness_final": 0.6412,
  "config": { "poblacion": 40, "generaciones": 40, "p_mutacion": 0.05, "torneo": 3 },
  "comparativa": {
    "con_todas":       { "f1": 0.601, "auc": 0.712 },
    "con_seleccionadas": { "f1": 0.634, "auc": 0.728 }
  }
}
```

### 3. `results/pso_historial.csv` — Derek

Una fila por iteración del PSO.

| columna | tipo | descripción |
|---|---|---|
| `iteracion` | int | 0, 1, 2, … |
| `mejor_costo` | float | log-loss del mejor global en esa iteración |
| `A` | float | mejor A hasta esa iteración |
| `B` | float | mejor B hasta esa iteración |

### 4. `results/pso_particulas.csv` — Derek *(OPCIONAL)*

Solo si quieren la **animación del enjambre** en vez de una gráfica de convergencia simple.
Si el archivo no existe, la app muestra la gráfica y ya — no se rompe nada.

| columna | tipo | descripción |
|---|---|---|
| `iteracion` | int | número de iteración |
| `particula` | int | id de la partícula (0..N-1) |
| `A` | float | posición en el eje A |
| `B` | float | posición en el eje B |

> Para no generar un archivo gigante: basta loguear **1 de cada 5 iteraciones**.

### 5. `models/calibrador.json` — Derek

```json
{
  "metodo": "platt",
  "A": 0.5724,
  "B": 0.1575,
  "brier_antes": 0.2412, "brier_despues": 0.2181,
  "logloss_antes": 0.6303, "logloss_despues": 0.6013,
  "ece_antes": 0.061, "ece_despues": 0.018
}
```

### 6. `results/curva_calibracion.csv` — Derek

Bins de probabilidad, **antes y después** de calibrar.

| columna | tipo | descripción |
|---|---|---|
| `momento` | str | `"antes"` o `"despues"` |
| `prob_predicha` | float | centro del bin (ej. 0.05, 0.15, …) |
| `frecuencia_real` | float | % real de victorias en ese bin |
| `n` | int | cuántos partidos cayeron en el bin |

### 7. `results/predicciones.csv` — Liam (al final, tras integrar)

La app necesita la probabilidad de **cada emparejamiento posible**. Con 30 equipos y considerando
local/visitante son **870 filas**.

| columna | tipo | descripción |
|---|---|---|
| `home_id` | int | team_id del local |
| `away_id` | int | team_id del visitante |
| `prob_local` | float | probabilidad calibrada de que gane el local |

### 8. `results/metricas_finales.json` — ambos

Lo que se muestra en la barra de estado y en el informe.

```json
{
  "modelo": "Regresión logística + features GA + calibración PSO",
  "fecha": "2026-08-04",
  "test": { "accuracy": 0.671, "f1": 0.702, "auc": 0.728, "brier": 0.218 },
  "n_train": 35000, "n_val": 8000, "n_test": 7864,
  "umbral_optimo": 0.52
}
```

### 9. `results/factores.csv` — Liam *(opcional pero recomendado)*

Reemplaza la gráfica de "Factores de la predicción", hoy inventada.

| columna | tipo | descripción |
|---|---|---|
| `feature` | str | nombre de la feature |
| `importancia` | float | peso absoluto / importancia relativa (0-1) |
| `seleccionada` | bool | si el GA la dejó activa |

---

## Cómo actualizar la app cuando tengan resultados

```bash
py scripts/preparar_datos_app.py
```

Lee todo lo de `results/` y `models/`, y escribe los JSON en `App/data/`.
Lo que falte, se reporta en consola y la app lo muestra como "pendiente".

---

## Qué NO hace la app

- No entrena modelos
- No corre el GA ni el PSO
- No calcula features
- No inventa probabilidades

Si un dato no está, se dice que no está.
