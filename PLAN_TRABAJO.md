# Plan de trabajo — Liam (Genéticos) & Derek (Enjambre)

**Proyecto:** Capstone IA Distribuida — Predicción NBA
**Entrega:** viernes 7 de agosto · **Hoy:** 30 de julio → **8 días**
**Entorno de trabajo:** Google Colab (notebooks). La app es solo la interfaz final.

---

## 0. Cómo encaja todo

```
   COLAB (aquí se hace todo el modelo)          APP (solo cascarón)
   ─────────────────────────────────────        ───────────────────
   Notebook Liam  → GA + modelo                 lee los CSV
   Notebook Derek → PSO + calibración   ───→    y los grafica
          ↓                                     (no calcula nada)
   CSVs descargados
```

La app **no ejecuta nada del modelo**. Cuando tengamos los CSVs, se ponen en
`Proyecto Final/results/` y se corre un script que los convierte al formato de la interfaz.
Eso es todo lo que la app hace.

---

## 1. El problema a resolver antes de repartir trabajo

En el pipeline las dos técnicas son **secuenciales**, no paralelas:

```
features → [GA selecciona features] → modelo entrenado → [PSO calibra] → probabilidad final
             ↑ Liam                                        ↑ Derek
```

Leído literal, Derek no puede empezar hasta que Liam termine. **Eso nos costaría 3 días.**

**La solución:** el PSO no necesita el modelo real para desarrollarse. Calibrar es una función pura:

```
(probabilidades, etiquetas) → parámetros (A, B) que minimizan el log-loss
```

Derek puede construir y validar TODO su PSO contra **probabilidades sintéticas** que él mismo genera,
y el día que lleguen las reales, su notebook no cambia: solo cambia el CSV de entrada.

**Conclusión: ambos arrancan hoy, en paralelo, sin bloqueos.**

---

## 2. Notas de Colab

Cada quien trabaja en su propio notebook. Lo que se comparte entre los dos se pasa como
**archivo CSV**, no como variable — los runtimes son independientes.

### Guardar y descargar resultados

```python
# Guardar
df.to_csv('ga_historial.csv', index=False)

# Descargar a la PC
from google.colab import files
files.download('ga_historial.csv')
```

### Trampas que nos pueden costar caro

| Problema | Consecuencia | Qué hacer |
|---|---|---|
| La sesión se desconecta a los ~90 min inactiva | Se pierde todo, incluidos los archivos del entorno | **Descargar los CSV apenas se generen**, no al final del día |
| Máximo ~12 h de runtime | Una corrida larga se corta a la mitad | El GA debe guardar checkpoint por generación (sección 4.3) |
| El entorno se reinicia y borra los archivos subidos | Volver a subir 27 MB del dataset | Tener el CSV a mano para re-subirlo rápido |

---

## 3. El contrato (lo único que hay que acordar antes de escribir código)

Es lo que permite trabajar en notebooks separados sin pisarse. **No se cambia sin avisar al otro.**

### Liam → Derek: `results/probabilidades_val.csv`

| columna | tipo | descripción |
|---|---|---|
| `game_id` | str | identificador del partido |
| `prob_cruda` | float | salida del modelo SIN calibrar, 0-1 |
| `y_real` | int | 1 si ganó el local, 0 si no |

**Mientras ese archivo no exista, Derek genera uno sintético** (sección 5) con las mismas columnas
pero **nombre distinto**: `probabilidades_val_sintetico.csv`.

> ⚠️ Los dos archivos NO pueden llamarse igual. Si comparten nombre, correr la celda del sintético
> sobrescribe el real sin avisar y se calibra sobre datos falsos sin darse cuenta.

### Derek → integración: `results/calibrador.json`

```json
{ "metodo": "platt", "A": 0.5724, "B": 0.1575,
  "ece_antes": 0.0676, "ece_despues": 0.0049,
  "brier_antes": 0.2088, "brier_despues": 0.2029,
  "logloss_antes": 0.6111, "logloss_despues": 0.5900 }
```

> El listado completo de archivos de salida (nombres y columnas exactas) está en
> **`App/CONTRATO_DATOS.md`**. Respetarlo tal cual = la app los levanta sola.

---

## 4. Notebook de LIAM — `01_modelo_y_genetico.ipynb`

### Orden de las secciones dentro del notebook

**⚠️ El GA va DESPUÉS del modelo, no antes.** Su función de fitness *es* entrenar un modelo:

```python
def fitness(cromosoma):
    features = [f for f, bit in zip(FEATURES, cromosoma) if bit]
    modelo = entrenar(X_train, y_train, features)   # ← necesita el modelo
    return f1_score(y_val, modelo.predict(X_val[features]))
```

Secuencia:

| # | Sección | Qué produce |
|---|---|---|
| 1 | Carga del CSV limpio de Emily | DataFrame base |
| 2 | **Feature engineering** (16 features) | features anti-leakage |
| 3 | **Split temporal** | train / val / test |
| 4 | **Funciones `entrenar()` y `evaluar()`** | la maquinaria que usará el GA |
| 5 | **Baseline** con las 16 features | número de referencia |
| 6 | **Algoritmo genético** | features seleccionadas |
| 7 | Modelo final + `probabilidades_val.csv` | ← esto es lo que Derek necesita |

### 4.1. Feature engineering — la regla que no se rompe

**Toda feature se calcula solo con partidos ANTERIORES a su fecha.**

```python
df = df.sort_values('game_date')
# El shift(1) es lo que impide que el partido se vea a si mismo
rolling = df.groupby('team_id')['pts'].shift(1).rolling(10).mean()
```

16 features candidatas, todas como diferencia local − visitante:
`win_rate_diff`, `pts_diff`, `pts_allowed_diff`, `fg_pct_diff`, `fg3_pct_diff`, `ast_diff`,
`tov_diff`, `reb_diff`, `streak_diff`, `rest_days_diff`, `home_win_rate_diff`, `h2h_diff`,
`net_rating_diff`, `elo_diff`, `standing_diff`, `b2b_diff`

### 4.2. Split TEMPORAL (nunca aleatorio)

Un split aleatorio entrenaría con partidos de 2023 para predecir 2019 — eso es ver el futuro.

| Split | Rango | Uso |
|---|---|---|
| **Train** | 1980 – 2015 | entrenar |
| **Validación** | 2016 – 2020 | fitness del GA + calibración de Derek |
| **Test** | 2021 – 2023 | **se toca UNA sola vez, el 4 de agosto** |

### 4.3. El GA

| Elemento | Definición |
|---|---|
| Cromosoma | vector binario de 16 bits |
| Fitness | F1 en validación − penalización por nº de features |
| Restricción dura | < 10 features → fitness = 0 (lo exige el PDF) |
| Selección | torneo, k=3 |
| Cruce | un punto |
| Mutación | bit-flip, p = 0.05 |
| Elitismo | el mejor pasa intacto |
| Población | 30–40 |
| Generaciones | 25–40 |

**Modelo base: regresión logística.** No Random Forest — el GA entrena ~1,600 veces
(40 × 40), y a 10 s por entrenamiento serían 4.5 horas, que en Colab no sobreviven.

**Dos cosas que hay que hacer sí o sí en Colab:**

```python
# 1) Cachear el fitness: con elitismo los cromosomas se repiten muchisimo
cache = {}
def fitness(crom):
    clave = tuple(crom)
    if clave in cache:
        return cache[clave]
    ...
    cache[clave] = valor
    return valor

# 2) Checkpoint por generacion: si Colab se cae, no se pierde la corrida
historial.append({'generacion': g, 'fitness_mejor': mejor, 'fitness_promedio': prom})
pd.DataFrame(historial).to_csv('ga_historial.csv', index=False)
```

> Prueba primero con **población 10 × 5 generaciones** para verificar que corre. Después escalas.

### 4.4. Salidas obligatorias

- `results/ga_historial.csv` — fitness mejor y promedio por generación
- `results/features_seleccionadas.json` — el subconjunto ganador + comparativa vs. las 16
- `results/probabilidades_val.csv` — **para Derek**
- `results/predicciones.csv` — los 870 emparejamientos (al final)

### Cronograma Liam

| Día | Tarea |
|---|---|
| **Jul 30** | Feature engineering + split temporal |
| **Jul 31** | `entrenar()`/`evaluar()` + baseline. **Pasarle `probabilidades_val.csv` a Derek** |
| **Ago 1** | GA corriendo en chico (10 × 5) |
| **Ago 2** | GA completo + historial + comparativa |
| **Ago 3** | Integración con Derek |

---

## 5. Notebook de DEREK — `02_enjambre_calibracion.ipynb`

### Qué resuelve

El modelo suelta probabilidades mal ajustadas: dice "85%" en partidos que en realidad se ganan el 77%.
Calibrar = encontrar dos números que corrijan esa distorsión:

```
prob_calibrada = sigmoid(A * logit(prob_cruda) + B)
```

**Es el único requisito duro que el PDF exige sobre el modelo.** No es opcional.

### 5.1. Arrancar HOY con datos sintéticos

> ⚠️ **Lo crítico:** la etiqueta `y` se sortea **a partir de** `p_ideal`. Si se genera aparte
> (ej. `rng.binomial(1, 0.58, n)`), las probabilidades no predicen nada y el PSO encontrará
> correctamente que lo óptimo es ignorarlas (`A ≈ 0`). Parecería un bug del PSO, pero el error
> estaría en los datos de prueba. *(Este script ya fue verificado.)*

```python
import numpy as np, pandas as pd
from scipy.special import expit, logit

rng = np.random.default_rng(42)
n = 4000

p_ideal = np.clip(rng.beta(2.9, 2.1, n), 0.02, 0.98)  # probabilidad verdadera
y = rng.binomial(1, p_ideal)                           # etiqueta sorteada DESDE p_ideal
p_cruda = expit(logit(p_ideal) * 1.6 - 0.25)           # version distorsionada del modelo

pd.DataFrame({
    'game_id': [f'SYN{i:05d}' for i in range(n)],
    'prob_cruda': p_cruda,
    'y_real': y,
}).to_csv('probabilidades_val_sintetico.csv', index=False)   # <- nombre DISTINTO al real
```

> ⚠️ **El sintético va en `probabilidades_val_sintetico.csv`, NO en `probabilidades_val.csv`.**
> Ese segundo nombre está reservado para el archivo real que produce Liam. Si se usa el mismo
> nombre, correr la celda del sintético sobrescribe el real sin avisar y se termina calibrando
> datos falsos creyendo que son reales — un fallo silencioso, imposible de detectar mirando
> los resultados.
>
> Recomendado: una sola variable arriba del notebook para cambiar de uno a otro.
>
> ```python
> ARCHIVO = 'probabilidades_val_sintetico.csv'   # prueba de sanidad
> # ARCHIVO = 'probabilidades_val.csv'           # datos reales de Liam
> df = pd.read_csv(ARCHIVO)
> print(f"Usando: {ARCHIVO}  |  {len(df)} filas")   # verificar SIEMPRE cual se cargo
> ```

### 5.2. La función que el PSO minimiza

```python
def log_loss(A, B, p, y):
    z = A * logit(np.clip(p, 1e-6, 1 - 1e-6)) + B
    q = np.clip(expit(z), 1e-9, 1 - 1e-9)
    return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))
```

### 5.3. Diseño del PSO

| Elemento | Valor |
|---|---|
| Partícula | posición `(A, B)` — espacio 2D |
| Inercia `w` | ≈ 0.7 |
| Cognitivo `c1` / Social `c2` | ≈ 1.5 cada uno |
| Clamp de velocidad | sí |
| Partículas | 20–40 |
| Iteraciones | 50–150 |
| Librería | `pyswarms` (`!pip install pyswarms`) o a mano (~30 líneas) |

### 5.4. Prueba de que tu PSO funciona

Con el CSV sintético debe encontrar aproximadamente:

| Parámetro | Esperado | Rango aceptable |
|---|---|---|
| `A` | 1/1.6 = 0.625 | 0.55 – 0.68 |
| `B` | 0.25/1.6 = 0.156 | 0.12 – 0.19 |

Y el log-loss debe bajar de ~0.630 a ~0.601. No dará el valor exacto (hay ruido de muestreo);
si cae en el rango, el algoritmo está correcto.

### 5.5. Cómo medir que la calibración sirvió — **ECE**

Se agrupan las predicciones en 10 bins y se compara lo predicho contra lo que pasó:

```python
def tabla_calibracion(p, y, n_bins=10):
    bordes = np.linspace(0, 1, n_bins + 1)
    filas = []
    for i in range(n_bins):
        lo, hi = bordes[i], bordes[i+1]
        m = (p >= lo) & (p < hi) if i < n_bins-1 else (p >= lo) & (p <= hi)
        if m.sum() == 0:
            continue
        filas.append({'prob_predicha': p[m].mean(),
                      'frecuencia_real': y[m].mean(),
                      'n': int(m.sum())})
    return pd.DataFrame(filas)

def ece(p, y, n_bins=10):
    t = tabla_calibracion(p, y, n_bins)
    brecha = (t['prob_predicha'] - t['frecuencia_real']).abs()
    return float((t['n'] / t['n'].sum() * brecha).sum())
```

| ECE | Lectura |
|---|---|
| < 0.02 | bien calibrado |
| 0.02 – 0.05 | calibración moderada |
| > 0.05 | claramente mal calibrado |

> 🔑 **Reporta ECE como métrica principal.** Brier y log-loss mezclan calibración con
> discriminación, y esconden la mejora: en la prueba que hicimos, ECE mejoró **92.8%** mientras
> Brier solo movió **2.8%**. Si solo reportas Brier, parece que el PSO no hizo nada.

### 5.6. Salidas obligatorias

- `results/calibrador.json` — A, B y las métricas antes/después
- `results/pso_historial.csv` — mejor costo por iteración
- `results/curva_calibracion.csv` — bins antes y después
- `results/pso_particulas.csv` *(opcional)* — posiciones por iteración, para animar el enjambre en la app

### Cronograma Derek

| Día | Tarea |
|---|---|
| **Jul 30** | CSV sintético + PSO básico corriendo |
| **Jul 31** | PSO validado (que recupere A ≈ 0.63, B ≈ 0.16) |
| **Ago 1** | ECE + tabla de calibración + curva antes/después |
| **Ago 2** | Cambiar al `probabilidades_val.csv` **real** de Liam y re-correr |
| **Ago 3** | Integración con Liam |

---

## 6. Integración y cierre

| Día | Tarea | Quién |
|---|---|---|
| **Ago 3** | Notebook final: features → GA → modelo → PSO → probabilidad calibrada | Ambos |
| **Ago 4** | Benchmarks sobre el set de **test** (primera y única vez que se toca) | Ambos |
| **Ago 4** | Poner los CSV en `Proyecto Final/results/` → correr `preparar_datos_app.py` | Liam |
| **Ago 5** | Documento de infraestructura (lo exige el PDF) | Ambos + Emily |
| **Ago 6** | Ensayo + colchón para bugs | Los tres |
| **Ago 7** | **Entrega y exposición** | Los tres |

### El paso de Colab a la app (5 minutos, el 4 de agosto)

```bash
# 1. Poner los CSV descargados de Colab en Proyecto Final/results/
# 2. Correr:
py scripts/preparar_datos_app.py
```

El script reporta qué encontró y qué falta. Lo que falte, la app lo muestra como "⏳ pendiente"
en vez de inventar datos.

---

## 7. Reglas de trabajo

1. **El contrato de la sección 3 no se cambia sin avisar.** Es lo único que nos mantiene desacoplados.
2. **Descargar los CSV apenas se generen.** Colab se desconecta y borra el entorno.
3. **Nadie toca el set de test hasta el 4 de agosto.** Si lo usamos para decidir algo, deja de ser test.
4. **Todo lo que se corra queda en `results/`.** Sin CSV guardado no hay gráfica en la app ni evidencia
   para el informe.
5. **Punto de sincronización diario**, aunque sea un mensaje: "voy por aquí / estoy trabado en esto".
6. **Si algo se traba más de medio día, se avisa.**

---

## 8. Riesgos

| Riesgo | Impacto | Mitigación |
|---|---|---|
| Emily se retrasa con el CSV limpio | Bloquea a Liam | Prototipar features sobre `nba_dataset_unido.csv`; el recorte se aplica después |
| Colab se desconecta a media corrida del GA | Se pierde el trabajo | Checkpoint por generación (sección 4.3) |
| El GA tarda demasiado | Bloquea a Liam | Regresión logística + cache de fitness + empezar con 10×5 |
| **El modelo ya venía bien calibrado** | El PSO "no hace nada" | Medir ECE **antes**. Si sale < 0.02, se reporta honestamente: es un hallazgo válido, no un fracaso |
| Quedar bajo 50,000 filas tras la limpieza | **Incumple el PDF** | Regular Season + Playoffs = 50,864 (margen: 864). Verificar apenas Emily entregue |
| Integración deja bugs sin tiempo | Riesgo el día de la expo | El 6 es colchón, no día de trabajo nuevo |
