/* HoopIQ — frontend.
 *
 * Los datos historicos (equipos, jugadores, comparativas, H2H) salen del dataset
 * y son reales. Todo lo que depende del MODELO (probabilidades, importancia de
 * features) se lee de App/data/*.json, que produce el pipeline en Python.
 * Si esos archivos no existen, se muestra "pendiente" -- nunca datos inventados.
 *
 * Contrato de archivos: ver App/CONTRATO_DATOS.md
 */

const state = {
  teams: [],
  teamsById: new Map(),
  players: [],
  history: {},
  teamStats: {},
  h2h: {},
  matchup: null,      // { t1, t2 } del ultimo partido predicho, para re-filtrar el H2H
  predicciones: null, // salida real del modelo (null = todavia no conectado)
  factores: null,     // importancia real de features
  metricas: null,     // metricas finales del modelo
};

const ANIO_MIN = 1980;
const ANIO_MAX = 2023; // el dataset termina el 2023-06-12

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);

/* Los datos del modelo son OPCIONALES: si el pipeline aun no corrio, el archivo
   no existe y la app lo reporta como pendiente en vez de romperse. */
async function cargarOpcional(ruta) {
  try {
    const r = await fetch(ruta);
    return r.ok ? await r.json() : null;
  } catch {
    return null;
  }
}

async function cargarDatos() {
  const [teams, players, history, teamStats, h2h] = await Promise.all([
    fetch("data/teams.json").then((r) => r.json()),
    fetch("data/players.json").then((r) => r.json()),
    fetch("data/team_history.json").then((r) => r.json()),
    fetch("data/team_stats.json").then((r) => r.json()),
    fetch("data/h2h.json").then((r) => r.json()),
  ]);
  state.teams = teams;
  state.players = players;
  state.history = history;
  state.teamStats = teamStats;
  state.h2h = h2h;
  teams.forEach((t) => state.teamsById.set(t.id, t));

  [state.predicciones, state.factores, state.metricas] = await Promise.all([
    cargarOpcional("data/predicciones.json"),
    cargarOpcional("data/factores.json"),
    cargarOpcional("data/metricas_finales.json"),
  ]);
}

/* La pill del navbar refleja si el modelo esta conectado o no. */
function actualizarEstadoModelo() {
  const el = $("#model-status");
  if (!el) return;

  if (state.predicciones && state.metricas) {
    const acc = state.metricas.test?.accuracy;
    el.classList.add("activo");
    el.innerHTML = `<span class="dot"></span>Modelo activo${acc ? ` · ${(acc * 100).toFixed(1)}% acc` : ""}`;
  } else if (state.predicciones) {
    el.classList.add("activo");
    el.innerHTML = `<span class="dot"></span>Modelo activo`;
  } else {
    el.classList.remove("activo");
    el.innerHTML = `<span class="dot"></span>Modelo: pendiente`;
  }
}

/* ---------------- Logos con fallback ---------------- */

function logoUrl(teamId) {
  return `https://cdn.nba.com/logos/nba/${teamId}/global/L/logo.svg`;
}

/* HTML interno (fallback + img) para colocar dentro de un contenedor con
   clase "logo-box" ya posicionado/dimensionado (team-badge, avatar, etc). */
function logoInnerHtml(teamId, abbr) {
  const fallback = `<span class="logo-fallback">${abbr || "?"}</span>`;
  if (!teamId) return fallback;
  const img = `<img class="logo-img" src="${logoUrl(teamId)}" alt="" loading="lazy" onerror="this.remove()">`;
  return fallback + img;
}

function initials(name) {
  if (!name) return "?";
  const parts = name.trim().split(/\s+/);
  const first = parts[0]?.[0] || "";
  const last = parts.length > 1 ? parts[parts.length - 1][0] : "";
  return (first + last).toUpperCase();
}

function teamByAbbr(abbr) {
  return state.teams.find((t) => t.abbreviation === abbr);
}

function avatarGradient(abbr) {
  const t = abbr ? teamByAbbr(abbr) : null;
  if (!t) return "linear-gradient(135deg, #3a3b40, #202124)";
  return `linear-gradient(135deg, ${t.colors.primary}, ${t.colors.secondary})`;
}

/* ---------------- Selector de equipos (predictor) ---------------- */

function poblarSelectores() {
  const ordenados = [...state.teams].sort((a, b) => a.full_name.localeCompare(b.full_name));
  const opciones = ordenados
    .map((t) => `<option value="${t.id}">${t.full_name}</option>`)
    .join("");
  $("#team1-select").insertAdjacentHTML("beforeend", opciones);
  $("#team2-select").insertAdjacentHTML("beforeend", opciones);
}

function actualizarBotonPredecir() {
  const t1 = $("#team1-select").value;
  const t2 = $("#team2-select").value;
  const btn = $("#predict-btn");
  btn.disabled = !t1 || !t2 || t1 === t2;
  btn.textContent = t1 && t2 && t1 === t2 ? "Elige dos equipos distintos" : "Predecir resultado";
}

/* Busca la probabilidad REAL producida por el pipeline en Python.
   Devuelve null si el modelo todavia no esta conectado -- en ese caso la UI
   avisa que falta, nunca inventa un numero. */
function probabilidadDelModelo(homeId, awayId) {
  const preds = state.predicciones?.partidos;
  if (!preds) return null;
  const p = preds[`${homeId}_${awayId}`];
  if (typeof p !== "number") return null;
  return { p1: p, p2: 1 - p };
}

function mostrarResultado() {
  const id1 = Number($("#team1-select").value);
  const id2 = Number($("#team2-select").value);
  if (!id1 || !id2 || id1 === id2) return;

  const t1 = state.teamsById.get(id1);
  const t2 = state.teamsById.get(id2);

  const pred = probabilidadDelModelo(id1, id2);
  if (!pred) {
    mostrarModeloPendiente(t1, t2);
    return;
  }
  const { p1, p2 } = pred;

  $("#result-side-1").style.background = `linear-gradient(135deg, ${t1.colors.primary}, ${t1.colors.secondary})`;
  $("#result-side-2").style.background = `linear-gradient(135deg, ${t2.colors.secondary}, ${t2.colors.primary})`;
  $("#r1-logo").innerHTML = logoInnerHtml(t1.id, t1.abbreviation);
  $("#r2-logo").innerHTML = logoInnerHtml(t2.id, t2.abbreviation);

  $("#r1-abbr").textContent = t1.abbreviation;
  $("#r2-abbr").textContent = t2.abbreviation;
  $("#r1-name").textContent = t1.full_name;
  $("#r2-name").textContent = t2.full_name;
  $("#r1-pct").textContent = Math.round(p1 * 100) + "%";
  $("#r2-pct").textContent = Math.round(p2 * 100) + "%";

  const gana1 = p1 >= p2;
  $("#r1-winner").style.display = gana1 ? "inline-flex" : "none";
  $("#r2-winner").style.display = gana1 ? "none" : "inline-flex";
  $("#result-side-1").classList.toggle("is-winner", gana1);
  $("#result-side-2").classList.toggle("is-winner", !gana1);

  $("#result-card").classList.add("show");
  state.matchup = { t1, t2 };
  aplicarTemaEquipos(t1, t2);
  renderRadar(t1, t2);
  renderComparativa(t1, t2);
  renderH2H();
  renderFactores();
  $("#insights").classList.add("show");
  $("#factors-card").style.display = "block";

  $("#result-card").scrollIntoView({ behavior: "smooth", block: "nearest" });
}

/* Sin modelo conectado no se muestra ninguna probabilidad, pero si el contexto
   real (comparativa y H2H), que sale directo del dataset historico. */
function mostrarModeloPendiente(t1, t2) {
  $("#result-card").classList.remove("show");
  state.matchup = { t1, t2 };
  aplicarTemaEquipos(t1, t2);
  renderRadar(t1, t2);
  renderComparativa(t1, t2);
  renderH2H();
  $("#insights").classList.add("show");

  $("#factors-card").style.display = "block";
  $("#factors-bars").innerHTML = `
    <div class="pendiente">
      <div class="pendiente-icono">⏳</div>
      <div class="pendiente-texto">
        <strong>El modelo todavía no está conectado</strong>
        <span>Abajo sí ves datos reales del histórico: perfil comparado y enfrentamientos directos.
        La probabilidad aparecerá cuando el pipeline genere <code>results/predicciones.csv</code>.</span>
      </div>
    </div>`;
  $("#insights").scrollIntoView({ behavior: "smooth", block: "nearest" });
}

/* ---------------- Efectos visuales ---------------- */

/* Tematiza los acentos de la pagina con los colores de los equipos elegidos. */
function aplicarTemaEquipos(t1, t2) {
  const raiz = document.documentElement;
  raiz.style.setProperty("--team1", t1.colors.primary);
  raiz.style.setProperty("--team2", t2.colors.primary);
  raiz.style.setProperty("--accent-red", t1.colors.primary);
  raiz.style.setProperty("--accent-blue", t2.colors.primary);
  raiz.style.setProperty(
    "--shadow-glow-red",
    `0 8px 28px -8px ${hexAlpha(t1.colors.primary, 0.5)}`
  );
  document.body.style.backgroundImage =
    `radial-gradient(ellipse 900px 500px at 15% -5%, ${hexAlpha(t1.colors.primary, 0.16)}, transparent 60%),` +
    `radial-gradient(ellipse 900px 500px at 85% 5%, ${hexAlpha(t2.colors.primary, 0.16)}, transparent 60%)`;
}

function hexAlpha(hex, alpha) {
  const h = hex.replace("#", "");
  const full = h.length === 3 ? h.split("").map((c) => c + c).join("") : h;
  const num = parseInt(full, 16);
  const r = (num >> 16) & 255;
  const g = (num >> 8) & 255;
  const b = num & 255;
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

/* ---------------- Visor de graficas a pantalla completa ---------------- */

function activarVisorGraficas() {
  const visor = $("#visor");
  if (!visor) return;

  const imagenes = [...document.querySelectorAll(".galeria figure")];
  if (!imagenes.length) return;

  const elImg = $("#visor-img");
  const elCap = $("#visor-caption");
  const elNum = $("#visor-contador");
  let actual = 0;

  const pintar = (i) => {
    actual = (i + imagenes.length) % imagenes.length;   // circular
    const fig = imagenes[actual];
    const img = fig.querySelector("img");
    elImg.src = img.getAttribute("src");
    elImg.alt = img.getAttribute("alt") || "";
    elCap.innerHTML = fig.querySelector("figcaption")?.innerHTML || "";
    elNum.textContent = `${actual + 1} de ${imagenes.length}  ·  ← → para navegar, Esc para cerrar`;
  };

  const abrir = (i) => { pintar(i); visor.classList.add("abierto"); document.body.style.overflow = "hidden"; };
  const cerrar = () => { visor.classList.remove("abierto"); document.body.style.overflow = ""; };

  imagenes.forEach((fig, i) =>
    fig.querySelector("img").addEventListener("click", () => abrir(i))
  );

  $("#visor-cerrar").addEventListener("click", cerrar);
  $("#visor-prev").addEventListener("click", () => pintar(actual - 1));
  $("#visor-next").addEventListener("click", () => pintar(actual + 1));

  // Clic en el fondo (no sobre la imagen ni los botones) cierra
  visor.addEventListener("click", (e) => {
    if (e.target === visor || e.target.classList.contains("visor-contenido")) cerrar();
  });

  document.addEventListener("keydown", (e) => {
    if (!visor.classList.contains("abierto")) return;
    if (e.key === "Escape") cerrar();
    else if (e.key === "ArrowLeft") pintar(actual - 1);
    else if (e.key === "ArrowRight") pintar(actual + 1);
  });
}

/* La seccion "¿Como funciona?" es larga: se muestra solo cuando se pide,
   para no alargar la pagina principal. */
function activarSeccionComoFunciona() {
  const seccion = $("#modelo");
  if (!seccion) return;

  const enlaces = [...document.querySelectorAll('a[href="#modelo"]')];
  const otros = [...document.querySelectorAll('.nav-links a:not([href="#modelo"])')];

  const mostrar = (visible) => {
    seccion.classList.toggle("visible", visible);
    enlaces.forEach((a) => a.classList.toggle("activo", visible));
    if (visible) {
      seccion.querySelectorAll(".reveal").forEach((el) => el.classList.add("revealed"));
      seccion.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  };

  enlaces.forEach((a) =>
    a.addEventListener("click", (e) => {
      e.preventDefault();
      mostrar(true);
    })
  );

  otros.forEach((a) => a.addEventListener("click", () => mostrar(false)));

  $("#cerrar-como")?.addEventListener("click", () => {
    mostrar(false);
    $("#prediccion").scrollIntoView({ behavior: "smooth", block: "start" });
  });

  // Permite entrar directo con la URL .../#modelo
  if (location.hash === "#modelo") mostrar(true);
}

/* Fade-up de secciones al entrar en viewport. */
function activarScrollReveal() {
  const objetivos = document.querySelectorAll("section, .predictor-card, .model-card");
  objetivos.forEach((el) => el.classList.add("reveal"));

  if (!("IntersectionObserver" in window)) {
    objetivos.forEach((el) => el.classList.add("revealed"));
    return;
  }

  const obs = new IntersectionObserver(
    (entradas) => {
      entradas.forEach((e) => {
        if (e.isIntersecting) {
          e.target.classList.add("revealed");
          obs.unobserve(e.target);
        }
      });
    },
    { threshold: 0.06, rootMargin: "0px 0px -40px 0px" }
  );
  objetivos.forEach((el) => obs.observe(el));
}

/* Inclinacion 3D sutil siguiendo el mouse, solo en dispositivos con puntero fino. */
function activarTilt() {
  if (!window.matchMedia("(hover: hover) and (pointer: fine)").matches) return;
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;

  const MAX = 7; // grados
  document.querySelectorAll(".player-grid, .team-grid").forEach((grid) => {
    grid.classList.add("tilt-wrap");

    grid.addEventListener("mousemove", (e) => {
      const card = e.target.closest(".player-card, .team-card");
      if (!card) return;
      const r = card.getBoundingClientRect();
      const px = (e.clientX - r.left) / r.width - 0.5;
      const py = (e.clientY - r.top) / r.height - 0.5;
      card.style.transform =
        `translateY(-2px) rotateX(${(-py * MAX).toFixed(2)}deg) rotateY(${(px * MAX).toFixed(2)}deg)`;
    });

    grid.addEventListener("mouseleave", () => {
      grid.querySelectorAll(".player-card, .team-card").forEach((c) => (c.style.transform = ""));
    });

    grid.addEventListener("mouseout", (e) => {
      const card = e.target.closest(".player-card, .team-card");
      if (card && !card.contains(e.relatedTarget)) card.style.transform = "";
    });
  });
}

/* ---------------- Comparativa de temporada (datos reales) ---------------- */

function compareBarRow(label, val1, val2, color1, color2, suffix, dec) {
  const v1 = Number(val1 ?? 0);
  const v2 = Number(val2 ?? 0);
  const maxVal = Math.max(v1, v2, 0.0001);
  const w1 = (v1 / maxVal) * 100;
  const w2 = (v2 / maxVal) * 100;
  const fmt = (v) => (dec !== undefined ? v.toFixed(dec) : v) + (suffix || "");
  return `
    <div class="bar-row">
      <div class="bar-label"><span>${fmt(v1)}</span><span>${label}</span><span>${fmt(v2)}</span></div>
      <div class="bar-track">
        <div class="bar-half left"><div class="bar-fill" style="width:${w1}%;background:${color1}"></div></div>
        <div class="bar-half"><div class="bar-fill" style="width:${w2}%;background:${color2}"></div></div>
      </div>
    </div>`;
}

function renderComparativa(t1, t2) {
  const s1 = state.teamStats.equipos?.[String(t1.id)];
  const s2 = state.teamStats.equipos?.[String(t2.id)];
  const ventana = state.teamStats.ventana || "";
  $("#compare-sub").textContent = `Promedios reales, ventana ${ventana}`;

  if (!s1 || !s2) {
    $("#compare-bars").innerHTML = `<div class="empty-state">Sin suficientes datos recientes para comparar.</div>`;
    return;
  }

  const c1 = t1.colors.primary;
  const c2 = t2.colors.primary;
  $("#compare-bars").innerHTML =
    compareBarRow("% Victorias", s1.win_pct * 100, s2.win_pct * 100, c1, c2, "%", 0) +
    compareBarRow("Puntos a favor", s1.pts_favor, s2.pts_favor, c1, c2, "", 1) +
    compareBarRow("Puntos en contra", s1.pts_contra, s2.pts_contra, c1, c2, "", 1) +
    compareBarRow("Rebotes", s1.reb, s2.reb, c1, c2, "", 1) +
    compareBarRow("Asistencias", s1.ast, s2.ast, c1, c2, "", 1) +
    compareBarRow("Últimos 10 (V)", s1.ultimos10_victorias, s2.ultimos10_victorias, c1, c2, "", 0);
}

/* ---------------- Radar chart (perfil comparado) ---------------- */

/* Ejes del radar. `invertir` = valor bajo es mejor (ej. puntos en contra). */
const EJES_RADAR = [
  { key: "pts_favor", label: "Ataque" },
  { key: "pts_contra", label: "Defensa", invertir: true },
  { key: "reb", label: "Rebotes" },
  { key: "ast", label: "Asistencias" },
  { key: "win_pct", label: "Forma" },
];

/* Min/max de cada eje en toda la liga, para normalizar 0-1. */
function rangosLiga() {
  const equipos = Object.values(state.teamStats.equipos || {});
  const rangos = {};
  EJES_RADAR.forEach(({ key }) => {
    const vals = equipos.map((e) => e[key]).filter((v) => typeof v === "number");
    rangos[key] = vals.length ? { min: Math.min(...vals), max: Math.max(...vals) } : { min: 0, max: 1 };
  });
  return rangos;
}

function normalizar(valor, key, rangos, invertir) {
  const { min, max } = rangos[key];
  if (typeof valor !== "number" || max === min) return 0.5;
  const n = (valor - min) / (max - min);
  const escalado = invertir ? 1 - n : n;
  return 0.12 + escalado * 0.88; // piso visual para que nada colapse al centro
}

function puntosPoligono(stats, rangos, cx, cy, radio) {
  return EJES_RADAR.map((eje, i) => {
    const angulo = (Math.PI * 2 * i) / EJES_RADAR.length - Math.PI / 2;
    const v = normalizar(stats[eje.key], eje.key, rangos, eje.invertir);
    return [cx + Math.cos(angulo) * radio * v, cy + Math.sin(angulo) * radio * v];
  });
}

function renderRadar(t1, t2) {
  const cont = $("#radar-chart");
  const s1 = state.teamStats.equipos?.[String(t1.id)];
  const s2 = state.teamStats.equipos?.[String(t2.id)];

  if (!s1 || !s2) {
    cont.innerHTML = `<div class="empty-state">Sin datos suficientes para el perfil.</div>`;
    return;
  }

  const size = 300;
  const cx = size / 2;
  const cy = size / 2;
  const radio = 105;
  const rangos = rangosLiga();
  const n = EJES_RADAR.length;

  const anillos = [0.25, 0.5, 0.75, 1]
    .map((r) => {
      const pts = EJES_RADAR.map((_, i) => {
        const a = (Math.PI * 2 * i) / n - Math.PI / 2;
        return `${cx + Math.cos(a) * radio * r},${cy + Math.sin(a) * radio * r}`;
      }).join(" ");
      return `<polygon class="radar-grid-ring" points="${pts}" />`;
    })
    .join("");

  const ejes = EJES_RADAR.map((eje, i) => {
    const a = (Math.PI * 2 * i) / n - Math.PI / 2;
    const x = cx + Math.cos(a) * radio;
    const y = cy + Math.sin(a) * radio;
    const lx = cx + Math.cos(a) * (radio + 20);
    const ly = cy + Math.sin(a) * (radio + 20) + 3;
    return `
      <line class="radar-axis-line" x1="${cx}" y1="${cy}" x2="${x}" y2="${y}" />
      <text class="radar-label" x="${lx}" y="${ly}">${eje.label}</text>`;
  }).join("");

  const forma = (stats, color) => {
    const pts = puntosPoligono(stats, rangos, cx, cy, radio);
    const path = pts.map(([x, y]) => `${x},${y}`).join(" ");
    const dots = pts.map(([x, y]) => `<circle class="radar-dot" cx="${x}" cy="${y}" fill="${color}" />`).join("");
    return `<polygon class="radar-shape" points="${path}" fill="${color}" stroke="${color}" />${dots}`;
  };

  cont.innerHTML = `
    <div>
      <svg viewBox="0 0 ${size} ${size}" role="img" aria-label="Perfil comparado de ambos equipos">
        ${anillos}
        ${ejes}
        ${forma(s1, t1.colors.primary)}
        ${forma(s2, t2.colors.primary)}
      </svg>
      <div class="radar-legend">
        <span><i style="background:${t1.colors.primary}"></i>${t1.abbreviation}</span>
        <span><i style="background:${t2.colors.primary}"></i>${t2.abbreviation}</span>
      </div>
    </div>`;
}

/* ---------------- Historial directo (datos reales, con rango de anios) ---------------- */

function poblarRangoH2H() {
  const opciones = [];
  for (let a = ANIO_MIN; a <= ANIO_MAX; a++) opciones.push(`<option value="${a}">${a}</option>`);
  $("#h2h-desde").innerHTML = opciones.join("");
  $("#h2h-hasta").innerHTML = opciones.join("");
  $("#h2h-desde").value = String(ANIO_MIN);
  $("#h2h-hasta").value = String(ANIO_MAX);
}

function renderH2H() {
  if (!state.matchup) return;
  const { t1, t2 } = state.matchup;
  const el = $("#h2h-content");

  let desde = Number($("#h2h-desde").value || ANIO_MIN);
  let hasta = Number($("#h2h-hasta").value || ANIO_MAX);
  if (desde > hasta) [desde, hasta] = [hasta, desde];

  const key = `${Math.min(t1.id, t2.id)}_${Math.max(t1.id, t2.id)}`;
  const todos = state.h2h[key] || [];
  const enRango = todos.filter((g) => g.anio >= desde && g.anio <= hasta);

  if (enRango.length === 0) {
    el.innerHTML = `<div class="empty-state">Sin enfrentamientos entre ${desde} y ${hasta}.</div>`;
    return;
  }

  let v1 = 0;
  let v2 = 0;
  enRango.forEach((g) => (g.ganador_id === t1.id ? v1++ : v2++));

  const ultimos = enRango.slice(0, 6);
  const filas = ultimos
    .map((g) => {
      const homeWin = g.ganador_id === g.home_id;
      return `
        <div class="h2h-row">
          <span class="h2h-date">${g.fecha}</span>
          <span class="h2h-score">
            <span class="${homeWin ? "win" : ""}">${g.home_abbr} ${g.home_pts ?? "-"}</span>
            &nbsp;–&nbsp;
            <span class="${!homeWin ? "win" : ""}">${g.away_pts ?? "-"} ${g.away_abbr}</span>
          </span>
        </div>`;
    })
    .join("");

  const nota =
    enRango.length > ultimos.length
      ? `<div class="search-hint" style="text-align:center;margin-top:8px;">y ${enRango.length - ultimos.length} enfrentamiento(s) más en este rango</div>`
      : "";

  el.innerHTML = `
    <div class="h2h-record">
      <span class="n">${v1}</span><span class="lbl">${t1.abbreviation}</span>
      <span class="sep">–</span>
      <span class="n">${v2}</span><span class="lbl">${t2.abbreviation}</span>
    </div>
    ${filas}
    ${nota}
  `;
}

/* ---------------- Factores de la prediccion (datos del modelo) ---------------- */

/* Importancia real de cada feature, producida por el pipeline en Python. */
function renderFactores() {
  const factores = state.factores;
  const cont = $("#factors-bars");

  if (!factores || !factores.length) {
    cont.innerHTML = `
      <div class="pendiente">
        <div class="pendiente-icono">⏳</div>
        <div class="pendiente-texto">
          <strong>Esperando la importancia de features</strong>
          <span>Se llenará cuando el pipeline genere <code>results/factores.csv</code>.</span>
        </div>
      </div>`;
    return;
  }

  const max = Math.max(...factores.map((f) => f.importancia)) || 1;
  cont.innerHTML = factores
    .map((f) => {
      const pct = (f.importancia / max) * 100;
      return `
      <div class="factor-row">
        <div class="factor-label">
          <span>${f.feature}${f.seleccionada === false ? ' <i class="descartada">descartada por el GA</i>' : ""}</span>
          <span>${f.importancia.toFixed(3)}</span>
        </div>
        <div class="factor-track">
          <div class="factor-fill${f.seleccionada === false ? " apagada" : ""}" style="width:${pct}%"></div>
        </div>
      </div>`;
    })
    .join("");
}

/* ---------------- Buscador de jugadores ---------------- */

function tarjetaJugador(p) {
  const equipo = p.team_abbreviation ? `${p.team_abbreviation}` : "Libre / retirado";
  const meta = [p.position, equipo].filter(Boolean).join(" · ");
  const flag = p.team_id
    ? `<span class="avatar-flag"><img src="${logoUrl(p.team_id)}" alt="" loading="lazy" onerror="this.parentElement.remove()"></span>`
    : "";
  return `
    <div class="player-card" data-id="${p.id}">
      <div class="avatar" style="background:${avatarGradient(p.team_abbreviation)}">
        ${initials(p.name)}
        ${flag}
      </div>
      <div class="info">
        <div class="pname">${p.name}</div>
        <div class="pmeta">${meta}</div>
      </div>
    </div>`;
}

function poblarFiltrosJugador() {
  const posiciones = [...new Set(state.players.map((p) => p.position).filter(Boolean))].sort();
  $("#filter-position").insertAdjacentHTML(
    "beforeend",
    posiciones.map((p) => `<option value="${p}">${p}</option>`).join("")
  );

  const equiposOrdenados = [...state.teams].sort((a, b) => a.full_name.localeCompare(b.full_name));
  $("#filter-team").insertAdjacentHTML(
    "beforeend",
    equiposOrdenados.map((t) => `<option value="${t.id}">${t.full_name}</option>`).join("")
  );
}

function actualizarEstiloFiltros() {
  ["filter-position", "filter-team", "filter-status"].forEach((id) => {
    $("#" + id).classList.toggle("active-filter", $("#" + id).value !== "");
  });
}

function buscarJugadores() {
  const grid = $("#player-grid");
  const hint = $("#player-hint");
  const query = $("#player-search").value;
  const q = query.trim().toLowerCase();

  const fPosicion = $("#filter-position").value;
  const fEquipo = $("#filter-team").value;
  const fEstado = $("#filter-status").value;
  actualizarEstiloFiltros();

  const hayFiltros = fPosicion || fEquipo || fEstado;

  if (q.length < 2 && !hayFiltros) {
    grid.innerHTML = "";
    hint.style.display = "block";
    hint.textContent = `Escribe al menos 2 letras, o usa los filtros, para buscar entre los ${state.players.length.toLocaleString("es")} jugadores registrados.`;
    return;
  }

  let candidatos = state.players;
  if (q.length >= 2) candidatos = candidatos.filter((p) => p.name.toLowerCase().includes(q));
  if (fPosicion) candidatos = candidatos.filter((p) => p.position === fPosicion);
  if (fEquipo) candidatos = candidatos.filter((p) => p.team_id === Number(fEquipo));
  if (fEstado) candidatos = candidatos.filter((p) => p.status === fEstado);

  const total = candidatos.length;
  const resultados = candidatos.slice(0, 30);

  if (resultados.length === 0) {
    grid.innerHTML = `<div class="empty-state">Sin resultados con estos criterios.</div>`;
    hint.style.display = "none";
    return;
  }

  hint.style.display = "block";
  hint.textContent = `${total.toLocaleString("es")} resultado(s)${total > 30 ? " (mostrando los primeros 30)" : ""}.`;
  grid.innerHTML = resultados.map(tarjetaJugador).join("");
}

function abrirModalJugador(id) {
  const p = state.players.find((x) => x.id === id);
  if (!p) return;

  const filas = [
    ["Posición", p.position || "N/D"],
    ["Altura", p.height ? p.height.replace("-", "' ") + '"' : "N/D"],
    ["Peso", p.weight ? `${p.weight} lb` : "N/D"],
    ["Edad", p.age ? `${p.age} años` : "N/D"],
    ["País", p.country || "N/D"],
    ["Universidad", p.school || "N/D"],
    ["Años en la NBA", p.years_pro ? `${p.years_pro} (${p.from_year}-${p.to_year})` : "N/D"],
    ["Draft", p.draft_year && p.draft_year !== "Undrafted" ? `${p.draft_year} · ronda ${p.draft_round} · pick ${p.draft_number}` : "No drafteado"],
  ];

  const equipo = p.team_abbreviation ? teamByAbbr(p.team_abbreviation) : null;
  const c1 = equipo ? equipo.colors.primary : "#3a3b40";
  const c2 = equipo ? equipo.colors.secondary : "#202124";

  $("#modal-content").innerHTML = `
    <button class="modal-close" id="modal-close">✕</button>
    <div class="entity-hero" style="--hero-c1:${c1};--hero-c2:${c2}">
      ${p.team_id ? `<img class="hero-logo" src="${logoUrl(p.team_id)}" alt="" onerror="this.remove()">` : ""}
      <div class="hero-scrim"></div>
      <div class="hero-content">
        <div class="avatar" style="background:${avatarGradient(p.team_abbreviation)}">
          ${initials(p.name)}
          ${p.team_id ? `<span class="avatar-flag"><img src="${logoUrl(p.team_id)}" alt="" onerror="this.parentElement.remove()"></span>` : ""}
        </div>
        <div>
          <h3>${p.name}</h3>
          <div class="hero-sub">${p.team_name || "Sin equipo actual"} · ${p.status === "Active" ? "Activo" : "Retirado"}</div>
          ${p.greatest_75 ? '<span class="hero-tag">⭐ NBA 75 Aniversario</span>' : ""}
        </div>
      </div>
    </div>
    <div class="detail-grid">
      ${filas.map(([k, v]) => `<div class="detail-item"><div class="k">${k}</div><div class="v">${v}</div></div>`).join("")}
    </div>
  `;
  abrirModal();
}

/* ---------------- Grid de equipos ---------------- */

function tarjetaEquipo(t) {
  return `
    <div class="team-card" data-id="${t.id}">
      <span class="team-badge logo-box" style="background:linear-gradient(135deg, ${t.colors.primary}, ${t.colors.secondary})">
        ${logoInnerHtml(t.id, t.abbreviation)}
      </span>
      <div>
        <div class="tname">${t.full_name}</div>
        <div class="tmeta">${t.conference} · ${t.division} · fundado ${t.year_founded}</div>
      </div>
    </div>`;
}

function renderEquipos(lista) {
  const grid = $("#team-grid");
  if (lista.length === 0) {
    grid.innerHTML = `<div class="empty-state">Sin resultados.</div>`;
    return;
  }
  grid.innerHTML = lista.map(tarjetaEquipo).join("");
}

function filtrarEquipos(query) {
  const q = query.trim().toLowerCase();
  if (!q) return renderEquipos(state.teams);
  const filtrados = state.teams.filter(
    (t) =>
      t.full_name.toLowerCase().includes(q) ||
      t.city.toLowerCase().includes(q) ||
      t.abbreviation.toLowerCase().includes(q)
  );
  renderEquipos(filtrados);
}

function abrirModalEquipo(id) {
  const t = state.teamsById.get(id);
  if (!t) return;
  const hist = state.history[String(id)] || [];

  const historialHtml = hist.length
    ? `<div class="history-list">
         <h4>Historial de franquicia</h4>
         ${hist
           .map(
             (h) => `<div class="history-row">
                        <span>${h.city} ${h.nickname}</span>
                        <span class="yrs">${h.year_founded}–${h.year_active_till}</span>
                      </div>`
           )
           .join("")}
       </div>`
    : "";

  const roster = state.players
    .filter((p) => p.team_id === id && p.status === "Active")
    .sort((a, b) => a.name.localeCompare(b.name));

  const rosterHtml = `
    <div class="roster-list">
      <h4><span>Plantilla actual</span><span>${roster.length} jugador(es)</span></h4>
      <div class="roster-grid">
        ${
          roster.length
            ? roster
                .map(
                  (p) => `
              <div class="roster-row" data-player-id="${p.id}">
                <span class="mini-avatar" style="background:${avatarGradient(p.team_abbreviation)}">${initials(p.name)}</span>
                <span>
                  <div class="r-name">${p.name}</div>
                  <div class="r-pos">${p.position || "N/D"}</div>
                </span>
              </div>`
                )
                .join("")
            : '<div class="empty-state">Sin jugadores activos registrados para este equipo.</div>'
        }
      </div>
    </div>`;

  $("#modal-content").innerHTML = `
    <button class="modal-close" id="modal-close">✕</button>
    <div class="entity-hero" style="--hero-c1:${t.colors.primary};--hero-c2:${t.colors.secondary}">
      <img class="hero-logo" src="${logoUrl(t.id)}" alt="" onerror="this.remove()">
      <div class="hero-scrim"></div>
      <div class="hero-content">
        <span class="team-badge logo-box" style="background:linear-gradient(135deg, ${t.colors.primary}, ${t.colors.secondary})">
          ${logoInnerHtml(t.id, t.abbreviation)}
        </span>
        <div>
          <h3>${t.full_name}</h3>
          <div class="hero-sub">${t.conference} · División ${t.division}</div>
        </div>
      </div>
    </div>
    <div class="detail-grid">
      <div class="detail-item"><div class="k">Ciudad</div><div class="v">${t.city}, ${t.state}</div></div>
      <div class="detail-item"><div class="k">Fundado</div><div class="v">${t.year_founded}</div></div>
      <div class="detail-item"><div class="k">Conferencia</div><div class="v">${t.conference}</div></div>
      <div class="detail-item"><div class="k">División</div><div class="v">${t.division}</div></div>
    </div>
    ${rosterHtml}
    ${historialHtml}
  `;
  abrirModal();
}

function abrirModal() {
  const modal = $("#modal-content");
  modal.scrollTop = 0; // sin esto hereda el scroll del modal anterior
  $("#overlay").classList.add("show");
}

function cerrarModal() {
  $("#overlay").classList.remove("show");
}

/* ---------------- Init ---------------- */

async function init() {
  await cargarDatos();

  $("#players-count").textContent = `${state.players.length.toLocaleString("es")} jugadores registrados`;
  actualizarEstadoModelo();
  poblarSelectores();
  poblarFiltrosJugador();
  poblarRangoH2H();
  renderEquipos(state.teams);

  $("#team1-select").addEventListener("change", actualizarBotonPredecir);
  $("#team2-select").addEventListener("change", actualizarBotonPredecir);
  $("#predict-btn").addEventListener("click", mostrarResultado);

  $("#player-search").addEventListener("input", () => buscarJugadores());
  $("#filter-position").addEventListener("change", () => buscarJugadores());
  $("#filter-team").addEventListener("change", () => buscarJugadores());
  $("#filter-status").addEventListener("change", () => buscarJugadores());

  $("#team-search").addEventListener("input", (e) => filtrarEquipos(e.target.value));
  $("#h2h-desde").addEventListener("change", renderH2H);
  $("#h2h-hasta").addEventListener("change", renderH2H);

  $("#player-grid").addEventListener("click", (e) => {
    const card = e.target.closest(".player-card");
    if (card) abrirModalJugador(Number(card.dataset.id));
  });

  $("#team-grid").addEventListener("click", (e) => {
    const card = e.target.closest(".team-card");
    if (card) abrirModalEquipo(Number(card.dataset.id));
  });

  $("#modal-content").addEventListener("click", (e) => {
    const row = e.target.closest(".roster-row");
    if (row) abrirModalJugador(Number(row.dataset.playerId));
  });

  $("#overlay").addEventListener("click", (e) => {
    if (e.target.id === "overlay" || e.target.id === "modal-close") cerrarModal();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") cerrarModal();
  });

  activarScrollReveal();
  activarTilt();
  activarSeccionComoFunciona();
  activarVisorGraficas();
}

init().catch((err) => {
  console.error("Error cargando HoopIQ:", err);
  document.body.insertAdjacentHTML(
    "afterbegin",
    `<div style="background:#3a1414;color:#ffb4b4;padding:14px 20px;font-family:sans-serif;font-size:14px;">
       No se pudieron cargar los datos (data/*.json). Si abriste el archivo directo con doble clic,
       el navegador bloquea la carga de JSON local — sirve la carpeta App con un servidor local, ej:
       <code>py -m http.server 8000</code> y abre <code>http://localhost:8000</code>.
     </div>`
  );
});
