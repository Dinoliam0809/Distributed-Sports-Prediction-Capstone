# Contexto del proyecto — para trabajar en Colab

> Documento de contexto para dárselo a un asistente de IA en Colab.
> Contiene los hechos verificados del dataset y las restricciones del proyecto.

---

## 1. Qué estamos construyendo

Proyecto Capstone universitario de **IA Distribuida**. Hay que predecir el resultado de partidos de
la NBA: dados dos equipos, estimar la **probabilidad de victoria de cada uno**.

El proyecto exige usar técnicas de IA distribuida. Elegimos dos, con roles separados:

| Técnica | Rol | Quién |
|---|---|---|
| **Algoritmos genéticos** | Selección de features (qué variables entran al modelo) | Yo (este notebook) |
| **Inteligencia de enjambre (PSO)** | Calibración de probabilidades | Mi compañero (otro notebook) |

**Este notebook cubre solo la parte del genético + el modelo.** La calibración con PSO va aparte.

---

## 2. El dataset

**Archivo:** `nba_dataset_unido.csv` (~27 MB)

Es la unión por `game_id` de tres CSV del *NBA Database* de Kaggle
(`wyattowalsh/basketball`): `game.csv` + `other_stats.csv` + `line_score.csv`.

| | |
|---|---|
| Filas | **65,642** (una por partido) |
| Columnas | **102** |
| Rango de fechas | **1946-11-01 a 2023-06-12** |
| Granularidad | 1 fila = 1 partido, con columnas `_home` y `_away` |

### Columnas principales (de `game.csv`, cobertura 100%)

**Identificación y contexto:**
`game_id`, `game_date`, `season_id`, `season_type`, `matchup_home`, `matchup_away`

**Equipos:**
`team_id_home`, `team_abbreviation_home`, `team_name_home`
`team_id_away`, `team_abbreviation_away`, `team_name_away`

**Resultado (ETIQUETA):**
`wl_home` → `"W"` si ganó el local, `"L"` si no

**Box score, para local y visitante (sufijos `_home` / `_away`):**
`pts`, `fgm`, `fga`, `fg_pct`, `fg3m`, `fg3a`, `fg3_pct`, `ftm`, `fta`, `ft_pct`,
`oreb`, `dreb`, `reb`, `ast`, `stl`, `blk`, `tov`, `pf`, `plus_minus`

**Otras (cobertura parcial):**
- De `other_stats.csv` (**solo 53.9%** de cobertura): `pts_paint`, `pts_2nd_chance`, `pts_fb`,
  `largest_lead`, `lead_changes`, `times_tied`, `total_turnovers`, `pts_off_to`
- De `line_score.csv` (**89.2%**): `pts_qtr1..4`, `pts_ot1..10`

> **Recomendación: trabajar solo con las columnas de `game.csv`.** Cubren el 100% de los partidos
> y tienen todo lo esencial. Las otras dos fuentes dejarían huecos en casi la mitad del histórico.

---

## 3. Hallazgos de calidad de datos (ya verificados)

### 3.1. Recorte de época
El dataset arranca en 1946, pero el **triple se introdujo en la temporada 1979-80**. Antes de eso
el juego es reglamentariamente distinto. Se recorta desde `1979-10-01`.

Ese recorte solo cuesta el 20% de las filas (la NBA era mucho más chica antes: ~400 partidos por
temporada vs. ~1,140 hoy).

### 3.2. Filtro por tipo de temporada — ⚠️ CUIDADO CON EL MÍNIMO DE FILAS

Tras el recorte de 1980:

| `season_type` | Filas |
|---|---|
| Regular Season | 47,929 |
| Playoffs | 2,935 |
| Pre Season | 1,536 |
| All-Star | 43 |

**El proyecto exige mínimo 50,000 filas.** Si se deja solo *Regular Season* quedan **47,929 → no
alcanza**. Hay que incluir *Playoffs*: **47,929 + 2,935 = 50,864**, con solo 864 filas de margen.

Se descartan *Pre Season* y *All-Star* (son exhibición, no reflejan fuerza real del equipo).

> Cualquier limpieza que elimine más de ~800 filas rompe el requisito. Verificar el conteo
> después de cada paso de limpieza.

### 3.3. Duplicados por texto inconsistente
Hay **56 partidos de All-Star duplicados** porque `season_type` aparece como `"All Star"` y
`"All-Star"` (mismo partido, dos filas). Ya se deduplicó por `game_id` en el archivo unido, pero
conviene verificar.

### 3.4. Nulos estructurales vs. datos no registrados
Son dos cosas distintas y se tratan diferente:

| Caso | Naturaleza | Tratamiento |
|---|---|---|
| `pts_ot1` nulo | **Estructural**: no hubo overtime | El nulo *es* la información. Rellenar con 0 es correcto |
| `fg3_pct` nulo en 1980 | **No registrado**: la estadística no se llevaba | Rellenar con 0 sería inventar datos |

Nulos reales en el recorte 1980+: `fg3_pct` (11.5%), `dreb`/`oreb` (11.4%), `stl` (11.2%),
`tov` (10.8%). Todos concentrados en los años 80, cuando esas estadísticas no se registraban
consistentemente.

### 3.5. Las columnas de overtime mezclan dos codificaciones
`pts_ot1_home` usa `NaN` en los años 80 y `0` desde el 2000 — ambos significan "no hubo overtime".
Contando bien, solo el **5.84%** de los partidos van a overtime (coincide con la referencia
histórica real de la NBA, ~6%).

### 3.6. `team_id` es estable ante reubicaciones
Verificado: Seattle SuperSonics → OKC Thunder mantienen el mismo `team_id` (1610612760). Lo mismo
la cadena Hornets/Pelicans/Bobcats. **Agrupar por `team_id`, nunca por nombre o abreviatura.**

---

## 4. Restricciones que NO se pueden romper

### 4.1. Prohibido usar información posterior al evento (leakage)

Esta es la restricción más importante del proyecto. **Ninguna columna de box score del partido que
se está prediciendo puede ser feature.** Los puntos, rebotes, asistencias y el `plus_minus` de ese
partido *son el resultado*.

La distinción es temporal, no de columna:

| | Del partido a predecir | De partidos anteriores |
|---|---|---|
| Box score | ❌ Prohibido — es el resultado | ✅ De ahí sale todo |

O sea: `pts_home` es a la vez la fuente de las mejores features **y** una fuente de leakage
catastrófico. Depende solo de **de qué fila se lee**.

Lo único usable directo de la fila a predecir: `game_date`, `team_id_home`, `team_id_away`,
`season_id`, `season_type`, y quién es local. `wl_home` es la etiqueta.

**Patrón obligatorio al construir features:**
```python
df = df.sort_values('game_date')
# El shift(1) es lo que impide que el partido se vea a si mismo
rolling = df.groupby('team_id')['pts'].shift(1).rolling(10).mean()
```

### 4.2. Split TEMPORAL, nunca aleatorio
Un split aleatorio entrenaría con partidos de 2022 para predecir 2019 — eso también es ver el futuro.

| Split | Rango | Uso |
|---|---|---|
| Train | 1980 – 2015 | entrenar |
| Validación | 2016 – 2020 | fitness del GA + calibración |
| Test | 2021 – 2023 | se toca UNA sola vez, al final |

### 4.3. Mínimo 10 features
El proyecto exige al menos 10 variables predictoras. El GA no puede seleccionar menos de 10
(restricción dura en la función de fitness).

### 4.4. Las features deben ser DIFERENCIAS entre los dos equipos
No columnas sueltas de cada equipo. Ejemplo: `pts_diff = promedio_pts_local − promedio_pts_visitante`.

---

## 5. ⚠️ El baseline que hay que superar

**La tasa de victoria local en el dataset es 60.85%.**

Eso significa que un modelo tonto que **siempre prediga "gana el local"** acierta el 60.85% de las
veces. Cualquier resultado por debajo o cerca de eso es inútil.

Ese es el número contra el cual se mide todo. Hay que reportarlo explícitamente.

---

## 6. Mi tarea en este notebook (en orden)

> ⚠️ **El GA va DESPUÉS del modelo, no antes.** Su función de fitness *es* entrenar un modelo, así
> que primero hay que tener la función de entrenar/evaluar.

| # | Paso | Salida |
|---|---|---|
| 1 | Cargar el CSV, recortar a 1980+ y a Regular Season + Playoffs | DataFrame base (~50,864 filas) |
| 2 | **Feature engineering**: 16 features tipo diferencia, todas anti-leakage | X, y |
| 3 | **Split temporal** train / val / test | 6 conjuntos |
| 4 | Funciones `entrenar(X, y, features)` y `evaluar(modelo, X, y, features)` | la maquinaria del GA |
| 5 | **Baseline**: modelo con las 16 features + baseline tonto (siempre local) | números de referencia |
| 6 | **Algoritmo genético** para seleccionar features | subconjunto ganador |
| 7 | Modelo final con las features elegidas | probabilidades |

### 6.1. Las 16 features candidatas (todas como diferencia local − visitante)

`win_rate_diff` · `pts_diff` · `pts_allowed_diff` · `fg_pct_diff` · `fg3_pct_diff` · `ast_diff` ·
`tov_diff` · `reb_diff` · `streak_diff` · `rest_days_diff` · `home_win_rate_diff` · `h2h_diff` ·
`net_rating_diff` · `elo_diff` · `standing_diff` · `b2b_diff`

Todas calculadas con ventanas móviles hacia atrás (últimos 5/10 partidos según la feature).

### 6.2. Diseño del algoritmo genético

| Elemento | Valor |
|---|---|
| Cromosoma | vector binario de 16 bits (1 = feature activa) |
| Fitness | F1 en validación − penalización por número de features |
| Restricción dura | menos de 10 features activas → fitness = 0 |
| Selección | torneo, k = 3 |
| Cruce | un punto |
| Mutación | bit-flip, p = 0.05 |
| Elitismo | el mejor pasa intacto a la siguiente generación |
| Población | 30–40 |
| Generaciones | 25–40 |

**Modelo base: regresión logística.** No Random Forest — el GA entrena ~1,600 veces (40 × 40) y
tiene que ser rápido. Además la regresión logística entrega probabilidades directamente, que es lo
que después se calibra.

**Dos cosas obligatorias en Colab:**
1. **Cachear el fitness** en un `dict` — con elitismo los cromosomas se repiten muchísimo
2. **Guardar el historial en cada generación** — si Colab se desconecta no se pierde la corrida

Probar primero con población 10 × 5 generaciones para verificar que corre, después escalar.

---

## 7. Archivos que este notebook debe producir

| Archivo | Contenido |
|---|---|
| `ga_historial.csv` | `generacion`, `fitness_mejor`, `fitness_promedio` — una fila por generación |
| `features_seleccionadas.json` | features activas, fitness final, config, y comparativa (16 features vs. las seleccionadas) |
| `probabilidades_val.csv` | `game_id`, `prob_cruda`, `y_real` — **esto lo necesita mi compañero para el PSO** |
| `predicciones.csv` | `home_id`, `away_id`, `prob_local` — los 870 emparejamientos posibles (30 equipos × 29) |
| `factores.csv` | `feature`, `importancia`, `seleccionada` |
| `metricas_finales.json` | métricas sobre el set de test |

> Los nombres y columnas deben respetarse tal cual: una app ya construida los consume
> automáticamente.

Descargar los CSV apenas se generen (`files.download(...)`) — Colab se desconecta a los ~90 min
inactivo y borra el entorno.

---

## 8. Resumen de números clave

| Dato | Valor |
|---|---|
| Filas totales del dataset | 65,642 |
| Filas tras recorte (1980+, Regular + Playoffs) | **50,864** |
| Mínimo exigido por el proyecto | 50,000 (margen: **864**) |
| Tasa de victoria local (baseline a superar) | **60.85%** |
| Features candidatas | 16 |
| Mínimo de features exigido | 10 |
| Cobertura de `game.csv` | 100% |
| Cobertura de `other_stats.csv` | 53.9% |
| Cobertura de `line_score.csv` | 89.2% |
| Partidos que van a overtime | 5.84% |
