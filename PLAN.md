# Proyecto Capstone — Predicción Deportiva Distribuida

**Materia:** IA Distribuida — Prof. Carlos B. Ogando M.
**Entrega:** viernes 7 de agosto
**Estado:** Fase 2 — deporte decidido (**Baloncesto / NBA**), planteamiento completo del problema en curso. Técnicas de IA distribuida a usar: **pendiente de decisión del equipo**. No se ha tocado código todavía.

---

## 1. Requisitos clave del PDF (resumen para no perder de vista)

| Bloque | Requisito |
|---|---|
| Datos | Dataset histórico de **≥ 50,000 filas** |
| Features | **≥ 10 features**, deben construirse solo con info *previa* al evento (no leakage), idealmente como **diferencias** entre participantes (`ranking_diff`, `win_rate_diff`, `h2h_diff`, etc.) |
| Etiqueta | Binaria: ¿ganó o no ganó el encuentro? |
| Preprocessing | Calidad de datos (nulos, mal formateados), estadísticas descriptivas, distribuciones, correlaciones |
| Modelo | Único requisito duro: **calibrar probabilidades**. Todo lo demás (algoritmo, framework) es libre |
| **Requisito que vale CERO si falta** | Debe usarse al menos uno de: **enjambre**, **algoritmos genéticos**, **aprendizaje federado** |
| Inferencia | Interfaz simple (consola, notebook, Streamlit, Gradio, web) que reciba "A vs B" y devuelva probabilidad + predicción |
| Entregables | Benchmarks/pruebas + documento de infraestructura técnica |
| Restricciones | Nada de info futura, nada de "solo estadísticas del partido actual" (debe haber historia) |
| Obligatorio | Exposición en clase, o no vale puntos |

**Ventaja de partida:** en Proyecto 4 ya construimos un sistema de aprendizaje federado completo en Flower (server_app, client_app, estrategias de agregación por familia de modelo, privacidad diferencial, umbral óptimo, etc.). Si el deporte elegido admite una partición natural en "clientes" no-IID (como hicimos con bancos por región), podemos **reutilizar arquitectura real ya probada**, no empezar de cero. Esto es el factor de riesgo más grande a la baja que tenemos disponible para un plazo de 11 días.

---

## 2. Análisis por deporte

### ⚽ Fútbol (soccer)
- **Datos:** Excelente. Football-Data.co.uk (CSVs gratuitos por liga/temporada), European Soccer Database en Kaggle (~25k partidos + stats de jugadores), FiveThirtyEight SPI. Combinando varias ligas/temporadas se supera 50k filas sin esfuerzo.
- **Features:** Muy documentadas — goles a favor/en contra, forma reciente, posición en tabla, historial H2H, rendimiento local/visitante. Los ejemplos `goals_diff`, `h2h_diff` del propio PDF calzan literal.
- **Fit con federado:** ⭐ El mejor de todos. Cada liga (Premier, LaLiga, Serie A, Bundesliga, Ligue 1) es un "cliente" natural y no-IID — exactamente el mismo patrón que "bancos por región" del proyecto anterior. Migrar el código de Flower sería casi directo.
- **Reto:** el empate existe como tercer resultado; hay que decidir cómo colapsarlo a "ganó / no ganó" (es razonable y está permitido por el PDF, pero hay que justificarlo bien).
- **Cultura/equipo:** popular en RD pero no el deporte de referencia del país.
- **Riesgo técnico:** Bajo.
- **"Chulo":** Alto — deporte global, mucho benchmark público para comparar resultados.

### 🏀 Baloncesto (NBA)
- **Datos:** Excelente. Dataset "wyattowalsh/basketball" en Kaggle (juegos NBA desde 1946, decenas de miles de filas con box scores completos), también `nba_api` en vivo.
- **Features:** Puntos, rebotes, asistencias, eficiencia ofensiva, rachas, back-to-back, local/visitante — todo estándar y bien documentado.
- **Fit con federado:** Bueno — partición por conferencia (Este/Oeste) o por era/década. Menos "natural" que fútbol pero perfectamente defendible.
- **Ventaja estructural:** **no hay empates** → la etiqueta binaria "ganó/no ganó" es limpia sin necesidad de justificar ningún colapso de clases.
- **Cultura/equipo:** Muy popular en RD, reglas simples y conocidas por todo el equipo.
- **Riesgo técnico:** Bajo.
- **"Chulo":** Alto — y coincide con el ejemplo textual del PDF (Lakers vs Celtics).

### ⚾ Béisbol (MLB)
- **Datos:** Masivo. Retrosheet (game logs desde 1871) y Lahman Database — cientos de miles de juegos, muy por encima del mínimo.
- **Features:** ERA del pitcher, promedio de bateo, rendimiento como local, rachas — requiere algo más de trabajo de ingeniería porque hay que decidir si el "actor" es el equipo o el pitcher abridor, pero está todo documentado.
- **Fit con federado:** Bueno — Liga Americana vs Liga Nacional, o por década/era.
- **Ventaja estructural:** sin empates, igual que basketball.
- **Cultura/equipo:** **La conexión cultural más fuerte de toda la lista** — deporte nacional de RD, con enorme cantidad de peloteros dominicanos en MLB. Fuerte punto a favor para el interés del equipo y para defender el proyecto con soltura frente al profesor.
- **Riesgo técnico:** Medio-bajo (la única fricción real es decidir la granularidad equipo vs. pitcher).
- **"Chulo":** Muy alto, por la cercanía cultural.

### 🎾 Tenis (ATP/WTA)
- **Datos:** Excelente y curado específicamente para este tipo de proyecto: el repositorio de Jeff Sackmann en GitHub (partidos ATP desde 1968, +60k filas; WTA aparte, también grande), de uso académico habitual.
- **Features:** Ranking ATP/WTA, historial H2H, superficie, edad, % de victorias — son **literalmente los ejemplos que da el PDF** (`ranking_diff`, `h2h_diff`).
- **Fit con federado:** Medio — se podría particionar por superficie (arcilla/césped/dura) o por categoría de torneo; un poco más forzado que fútbol pero viable.
- **Ventaja estructural:** es 1v1 puro (Jugador A vs Jugador B, calca el ejemplo del PDF), sin empates, sin alineaciones de equipo que complicar. Probablemente **la estructura de datos más simple de toda la lista**.
- **Cultura/equipo:** menor relevancia en RD que béisbol/básquet, pero no requiere conocimiento profundo de reglas para modelarlo bien.
- **Riesgo técnico:** Bajo.
- **"Chulo":** Medio — técnicamente muy limpio y fácil de explicar, pero menos "gancho" emocional en la sala.

### 🏐 Voleibol
- **Datos:** Débil. No hay un dataset público estándar con ≥50k filas fácilmente accesible; ligas fragmentadas, poco open data histórico.
- **Riesgo:** Alto — probablemente no se cumple el requisito duro de filas sin recurrir a scraping extenso, lo cual consume tiempo que no sobra en 11 días.
- **Veredicto:** No recomendado.

### 🥊 Boxeo
- **Datos:** Débil-medio. BoxRec tiene información pero no hay export público limpio; los datasets de Kaggle rondan 10-20k peleas, con categorías de peso inconsistentes y muchos nulos.
- **Cultura/equipo:** buena conexión (boxeadores dominicanos reconocidos), pero el riesgo de datos pesa más que el atractivo.
- **Riesgo:** Alto de no llegar a 50k filas limpias.
- **Veredicto:** No recomendado dado el plazo.

### 🏎️ Fórmula 1
- **Datos:** Riesgo alto. Ergast API / dataset de Kaggle tiene resultados desde 1950, pero al nivel "carrera x piloto" son solo ~26,000 filas en toda la historia — no alcanza 50k sin bajar a datos de vuelta por vuelta, lo que cambia la naturaleza del problema (deja de ser "quién ganó el evento").
- **Complejidad adicional:** no es 1v1, es una carrera multi-participante — hay que reformular a comparaciones pareadas para encajar en el formato "A vs B" que pide el PDF.
- **Cultura/equipo:** creciente pero no fuerte en RD.
- **Veredicto:** No recomendado — riesgo real de no cumplir el mínimo duro de filas.

### 🏁 NASCAR
- **Datos:** Similar o peor que F1 — comunidad de datos abiertos más pequeña.
- **Cultura/equipo:** prácticamente nula en RD.
- **Veredicto:** No recomendado.

### 🥋 MMA (UFC)
- **Datos:** Débil. El dataset UFC-Stats de Kaggle tiene ~6,000-7,000 peleas — muy por debajo de 50k. Combinar con otras organizaciones (Bellator, ONE) no garantiza llegar al mínimo y añade inconsistencia de formato.
- **Veredicto:** No recomendado — alto riesgo de incumplir el requisito duro (vale cero si no se cumple).

### 🎮 Esports (Dota2 / LoL / CS:GO)
- **Datos:** Excelente en volumen — OpenDota API y datasets de Kaggle tienen millones de partidas, se supera 50k sin problema.
- **Features:** Ricas y 100% cuantitativas (KDA, gold diff, objetivos, duración de partida) — muy amigable para ML, aunque requiere que el equipo entienda el juego para justificar las features con criterio.
- **Fit con federado:** Bueno — partición por región de servidor (NA/EU/KR/CN), análogo directo a "bancos por región" del proyecto anterior.
- **Cultura/equipo:** depende del gusto personal del equipo; menos conexión con una audiencia académica tradicional dominicana.
- **Riesgo técnico:** Bajo-medio.
- **"Chulo":** Alto si al equipo le gustan los videojuegos, bajo si prefieren deportes tradicionales.

---

## 3. Tabla comparativa

| Deporte | Datos ≥50k | Features ricas | Fit federado | Sin empates | Cultura RD | Riesgo plazo | Chulo |
|---|---|---|---|---|---|---|---|
| Fútbol | ✅✅ | ✅✅ | ⭐⭐⭐ | ❌ (hay empate) | 🟡 media | Bajo | Alto |
| Baloncesto | ✅✅ | ✅✅ | ⭐⭐ | ✅ | 🟢 alta | Bajo | Alto |
| Béisbol | ✅✅✅ | ✅ | ⭐⭐ | ✅ | 🟢 muy alta | Bajo-medio | Muy alto |
| Tenis | ✅✅ | ✅✅ | ⭐ | ✅ | 🟡 media | Bajo | Medio |
| Voleibol | ❌ | — | — | — | — | Alto | — |
| Boxeo | 🟡 riesgoso | 🟡 | — | — | 🟢 | Alto | Medio |
| Fórmula 1 | ❌ (a nivel evento) | 🟡 | — | — | 🟡 | Alto | Alto |
| NASCAR | ❌ | 🟡 | — | — | ❌ | Alto | Bajo |
| MMA | ❌ | 🟡 | — | — | 🟡 | Alto | Medio-alto |
| Esports | ✅✅✅ | ✅✅ | ⭐⭐ | ✅ | ❌ variable | Bajo-medio | Variable |

**Tier 1 (recomendados, bajo riesgo):** Baloncesto, Béisbol, Fútbol, Tenis
**Tier 2 (viable, depende del gusto del equipo):** Esports
**Tier 3 (no recomendados, riesgo real de no cumplir el mínimo de 50k filas o datos demasiado sucios):** Voleibol, Boxeo, F1, NASCAR, MMA

---

## 4. Recomendación

De los cuatro finalistas, cada uno gana en un eje distinto:

- **Fútbol** gana en *reutilización de arquitectura federada* — las ligas como clientes no-IID son casi un calco de "bancos por región" de Proyecto 4. Menor riesgo de reinventar la rueda en la parte distribuida.
- **Baloncesto** gana en *balance general* — datos excelentes, sin empates (etiqueta binaria limpia sin trucos), alta familiaridad del equipo, y el propio PDF usa Lakers/Celtics como ejemplo textual.
- **Béisbol** gana en *conexión cultural y capacidad de defensa oral* — es el deporte que el equipo probablemente domina mejor en términos de reglas y contexto, lo cual ayuda mucho a la hora de responder preguntas específicas del profesor (aprendizaje del proyecto anterior: dudar en vivo costó puntos).
- **Tenis** gana en *simplicidad estructural* — 1v1 puro, sin empates, sin alineación de equipo, y los ejemplos de features del PDF están calcados para tenis.

Mi sugerencia, sin que sea decisión cerrada: **Baloncesto o Béisbol** como primera opción por el balance riesgo/cultura/dato limpio, con **Fútbol** como alternativa fuerte si el equipo quiere priorizar la reutilización directa del código federado ya construido.

---

## 5. Próximos pasos (pendientes de decidir)

1. ~~Elegir el deporte definitivo entre el equipo.~~ ✅ **Decidido: Baloncesto (NBA)**
2. Confirmar la fuente exacta del dataset y validar que realmente llega a 50k filas limpias.
3. Decidir qué técnica(s) de IA distribuida se usarán — **pendiente, lo define el equipo** (ver sección 6.9 para el espacio de opciones sobre la mesa).
4. Definir roles del equipo para este proyecto (a determinar).
5. Armar cronograma hacia el 7 de agosto.

---

## 6. Planteamiento completo — Baloncesto (NBA)

> Deporte decidido por el equipo. Esta sección cubre **Parte 1 y Parte 2 del PDF** (recolección y procesamiento de datos) a nivel de diseño, antes de tocar código. **Parte 3 (técnica de IA distribuida) queda deliberadamente fuera de esta sección** — el equipo decidirá aparte qué técnica(s) usar y con qué idea de implementación.

### 6.1. Definición del problema

- Evento: **Equipo A (local) vs Equipo B (visitante)**, en una fecha/temporada futura.
- Salida del sistema: probabilidad calibrada de que el Equipo A gane (0–1), probabilidad complementaria para el Equipo B, y una predicción binaria usando el umbral óptimo (no necesariamente 0.5, mismo criterio que usamos en Proyecto 4 con `precision_recall_curve`).
- Ventaja estructural clave de la NBA: **no existen empates**. La etiqueta `home_win` (1/0) es exacta desde el dato crudo, sin necesidad de colapsar una tercera clase como hubiera pasado con fútbol.

### 6.2. Fuente de datos (Parte 1 del PDF — mínimo 50,000 filas)

Opciones evaluadas:

| Fuente | Cobertura | Filas aprox. | Pros | Contras |
|---|---|---|---|---|
| **Kaggle `wyattowalsh/basketball`** (recomendada) | Juegos NBA desde 1946 hasta la actualidad, formato SQLite/CSV, incluye box scores de equipo y jugador | +65,000 juegos | Sobra el mínimo de 50k por mucho, temporada regular + playoffs, muy usado académicamente | Mezcla eras de juego muy distintas (ver 6.7) |
| Kaggle `nathanlauga/nba-games` | 2004–2020 | ~26,000 juegos | Reglas modernas y consistentes | Sola no llega a 50k |
| `nba_api` (librería Python, consulta stats.nba.com en vivo) | Cualquier temporada, incluida la actual | Variable | Ideal para la **demo de inferencia** con un partido real/reciente | No es fuente masiva confiable para el entrenamiento (rate limits); dependencia de red en vivo |

**Recomendación:** usar `wyattowalsh/basketball` como fuente principal de entrenamiento, recortando probablemente desde 1979-80 (temporada en que se introduce la línea de 3 puntos) para tener un juego reglamentariamente consistente — igual se supera 50k filas por un margen amplio. `nba_api` queda reservada solo para alimentar la demo en vivo con un partido reciente, no como fuente de entrenamiento.

### 6.3. Unidad de análisis (grano de la fila)

- **1 fila = 1 partido**, con columnas para equipo local y equipo visitante y las features en formato *diff* (visitante − local o viceversa, a definir con consistencia). Esto calza directamente con el formato "Equipo A vs Equipo B" que pide el PDF en el ejemplo de inferencia (Lakers vs Celtics).

### 6.4. Etiqueta

- `home_win`: 1 si el equipo local ganó, 0 si no. Sin ambigüedad, sin empates que tratar.

### 6.5. Features candidatas (mínimo 10 requeridas por el PDF, todas como diferencia entre participantes)

| Categoría | Feature (diff) | Descripción |
|---|---|---|
| Forma reciente | `win_rate_diff` | % de victorias en los últimos 5/10 partidos |
| Ofensiva | `pts_diff` | Promedio de puntos anotados (rolling) |
| Defensiva | `pts_allowed_diff` | Promedio de puntos recibidos (rolling) |
| Eficiencia de tiro | `fg_pct_diff`, `fg3_pct_diff` | % de campo y de triples (rolling) |
| Control de balón | `ast_diff`, `tov_diff` | Asistencias y pérdidas de balón (rolling) |
| Rebotes | `reb_diff` | Rebotes totales (rolling) |
| Racha | `streak_diff` | Victorias/derrotas consecutivas |
| Descanso/fatiga | `rest_days_diff` | Días desde el último partido (detecta back-to-backs) |
| Rendimiento local/visitante | `home_win_rate_diff` | % de victorias históricas específicamente como local (o visitante) |
| Historial directo | `h2h_diff` | % de victorias en enfrentamientos recientes entre ambos equipos |
| Posición/fuerza | `net_rating_diff`, `standing_diff` | Diferencial de puntos por posesión y posición en tabla |
| Meta-feature (opcional) | `elo_diff` | Rating Elo construido incrementalmente partido a partido — muy usado en literatura de predicción NBA, feature fuerte por sí sola |

Esto da 10–12 features `*_diff`, cumpliendo de sobra el mínimo del PDF y siguiendo exactamente el patrón de ingeniería de características que exige el documento.

### 6.6. Prevención de fuga de información (leakage) — restricción dura del PDF

- Toda estadística rolling se calcula usando **solo partidos anteriores** a la fecha del partido a predecir (shift temporal antes de agregar).
- **Nunca** se usa el box score del propio partido a predecir como feature — cumple explícitamente la restricción "no usar únicamente estadísticas del partido actual".
- Los primeros partidos de cada equipo en una temporada (historial insuficiente) necesitan una regla explícita: ventana de calentamiento, o arrastre de las estadísticas de cierre de la temporada anterior.

### 6.7. Calidad de datos (Parte 2.1 del PDF)

- **Nulos por columna** — especial atención a temporadas antiguas: robos (STL) y tapones (BLK) no se registraban oficialmente antes de 1973-74; el triple (3P) no existe antes de 1979-80.
- **Formatos inconsistentes** — IDs de franquicia a través de reubicaciones/cambios de nombre (ej. Seattle SuperSonics → OKC Thunder, Charlotte Bobcats → Hornets, New Jersey Nets → Brooklyn Nets) deben mapearse a un identificador de franquicia único para que el historial no se "rompa" en el cambio de nombre.
- **Estadísticas descriptivas** por columna (media, mediana, mínimo, máximo, desviación estándar).
- **Distribuciones** de las features clave, comparando partidos ganados vs. perdidos.
- **Correlaciones** entre variables (ej. ¿qué tan correlacionado está `win_rate_diff` con el resultado? ¿hay multicolinealidad entre `pts_diff` y `net_rating_diff`?).
- **Otros hallazgos** — decidir y documentar el recorte de era (6.2) como parte de este análisis, con evidencia de por qué se recorta.

### 6.8. Restricciones del PDF — checklist de cumplimiento por diseño

- ✅ Nada de información futura (todo el feature engineering es rolling hacia atrás, ver 6.6).
- ✅ Nada de "solo estadísticas del partido actual" (todas las features son históricas agregadas).
- ⏳ Calibración de probabilidades — requisito duro de modelo, técnica exacta (Platt scaling / isotonic regression / etc.) queda para la fase de modelado, no de este planteamiento.

### 6.9. Parte 3 del PDF (técnica de IA distribuida) — **DECIDIDO: Algoritmos Genéticos + Inteligencia de Enjambre**

Se descarta aprendizaje federado: no hay una razón de negocio real para justificarlo (los datos NBA son públicos, a diferencia del proyecto de fraude donde había regulación/privacidad genuina de por medio). Se pierde la reutilización directa de la arquitectura Flower de Proyecto 4, pero el equipo ya tiene experiencia previa en ambas técnicas elegidas.

Roles claramente separados para evitar redundancia entre las dos metaheurísticas:

**Algoritmos Genéticos → Selección de features** (justo después de la limpieza de Emily, antes de entrenar el modelo oficial)
- Pool de ~15-20 features candidatas (superset de las definidas en 6.5).
- Cromosoma: vector binario (1 feature = 1 bit).
- Fitness: F1/AUC en validación del modelo entrenado con el subconjunto activo; penalización si quedan menos de 10 features activas (mínimo del PDF).
- Selección por torneo, cruce de un punto, mutación bit-flip (~0.05).
- Población 30-50, 20-30 generaciones.
- Librería: DEAP.

**Inteligencia de Enjambre (PSO) → Calibración de probabilidades** (último paso antes de la interfaz de inferencia)
- Partícula = parámetros de una función de calibración paramétrica (Platt scaling: A, B; o temperature scaling: T).
- Costo a minimizar: Brier score o log-loss en validación.
- Librería: pyswarms.
- Conecta directo con el único requisito duro del PDF sobre el modelo (calibrar probabilidades).
- Extensión opcional si sobra tiempo: usar el mismo PSO para afinar 1-2 hiperparámetros continuos del modelo base antes de calibrar.

### 6.10. Parte 4 del PDF (inferencia) — a nivel de diseño, sin implementar aún

- Input esperado: Equipo A, Equipo B, temporada/fecha.
- Output esperado: probabilidad Equipo A, probabilidad Equipo B, predicción — mismo formato del ejemplo del PDF (Lakers 63% / Celtics 37% / Predicción: Lakers).
- El sistema de inferencia debe recalcular las features diff en el momento de la consulta, usando el historial más reciente disponible de cada equipo (posible uso de `nba_api` aquí, ver 6.2).
