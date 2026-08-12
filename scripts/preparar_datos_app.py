# -*- coding: utf-8 -*-
"""Capa de integracion: modelo (Python) -> app (JS).

Lee lo que produce el pipeline en results/ y models/, y escribe los JSON que la
app consume en App/data/.

Este script NO entrena, NO optimiza y NO calcula nada del modelo. Solo convierte
formatos. Lo que falte se reporta y la app lo muestra como pendiente.

Uso:
    py scripts/preparar_datos_app.py

Formato de entrada esperado: ver App/CONTRATO_DATOS.md
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
RESULTS = RAIZ / "results"
MODELS = RAIZ / "models"
DESTINO = RAIZ / "App" / "data"

ok: list[str] = []
faltan: list[str] = []


def escribir(nombre: str, data) -> None:
    DESTINO.mkdir(parents=True, exist_ok=True)
    ruta = DESTINO / nombre
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    tam = ruta.stat().st_size / 1024
    ok.append(f"{nombre} ({tam:.1f} KB)")


def leer_csv(nombre: str) -> pd.DataFrame | None:
    ruta = RESULTS / nombre
    if not ruta.exists():
        faltan.append(f"results/{nombre}")
        return None
    return pd.read_csv(ruta)


def leer_json(*candidatas: Path) -> dict | None:
    """Acepta varias rutas posibles: al bajar de Colab todo suele quedar en
    results/, pero calibrador.json tambien puede venir en models/."""
    for ruta in candidatas:
        if ruta.exists():
            with open(ruta, encoding="utf-8") as f:
                return json.load(f)
    faltan.append(str(candidatas[0].relative_to(RAIZ)))
    return None


# ---------------------------------------------------------------- GA
def preparar_ga() -> None:
    hist = leer_csv("ga_historial.csv")
    sel = leer_json(RESULTS / "features_seleccionadas.json")
    if hist is None or sel is None:
        return

    activas = set(sel.get("features_activas", []))
    salida = {
        "generaciones": [
            {
                "generacion": int(r.generacion),
                "fitness_mejor": float(r.fitness_mejor),
                "fitness_promedio": float(r.fitness_promedio),
            }
            for r in hist.itertuples()
        ],
        "features": [
            {"nombre": f, "activa": f in activas} for f in sel.get("features_todas", [])
        ],
        "fitness_final": sel.get("fitness_final"),
        "config": sel.get("config", {}),
        "comparativa": sel.get("comparativa"),
    }
    escribir("ga_historial.json", salida)


# ---------------------------------------------------------------- PSO
def preparar_pso() -> None:
    hist = leer_csv("pso_historial.csv")
    calib = leer_json(RESULTS / "calibrador.json", MODELS / "calibrador.json")
    if hist is None:
        return

    salida = {
        "iteraciones": [
            {
                "iteracion": int(r.iteracion),
                "mejor_costo": float(r.mejor_costo),
                "A": float(r.A),
                "B": float(r.B),
            }
            for r in hist.itertuples()
        ],
        "resultado": (
            {"A": calib.get("A"), "B": calib.get("B"), "metodo": calib.get("metodo")}
            if calib
            else {}
        ),
    }
    escribir("pso_historial.json", salida)


def preparar_particulas() -> None:
    """Opcional: si Derek loguea posiciones, la app anima el enjambre real."""
    ruta = RESULTS / "pso_particulas.csv"
    if not ruta.exists():
        return  # opcional, no se reporta como faltante

    df = pd.read_csv(ruta)
    cuadros = [
        {
            "iteracion": int(it),
            "puntos": [[float(a), float(b)] for a, b in zip(g["A"], g["B"])],
        }
        for it, g in df.groupby("iteracion")
    ]
    margen_a = (df["A"].max() - df["A"].min()) * 0.08 or 0.5
    margen_b = (df["B"].max() - df["B"].min()) * 0.08 or 0.5

    escribir(
        "pso_particulas.json",
        {
            "cuadros": cuadros,
            "limites": {
                "a_min": float(df["A"].min() - margen_a),
                "a_max": float(df["A"].max() + margen_a),
                "b_min": float(df["B"].min() - margen_b),
                "b_max": float(df["B"].max() + margen_b),
            },
        },
    )


# ---------------------------------------------------------------- Calibracion
def preparar_calibracion() -> None:
    curva = leer_csv("curva_calibracion.csv")
    calib = leer_json(RESULTS / "calibrador.json", MODELS / "calibrador.json")
    if curva is None:
        return

    def bins(momento: str) -> list[dict]:
        sub = curva[curva["momento"] == momento].sort_values("prob_predicha")
        return [
            {
                "prob_predicha": float(r.prob_predicha),
                "frecuencia_real": float(r.frecuencia_real),
                "n": int(r.n),
            }
            for r in sub.itertuples()
        ]

    salida = {"antes": bins("antes"), "despues": bins("despues")}
    if calib:
        salida["metricas"] = {
            k: calib.get(k)
            for k in ("brier_antes", "brier_despues", "logloss_antes", "logloss_despues",
                      "ece_antes", "ece_despues")
            if calib.get(k) is not None
        }
    escribir("curva_calibracion.json", salida)


# ---------------------------------------------------------------- Predicciones
def preparar_predicciones() -> None:
    df = leer_csv("predicciones.csv")
    if df is None:
        return

    partidos = {
        f"{int(r.home_id)}_{int(r.away_id)}": round(float(r.prob_local), 4)
        for r in df.itertuples()
    }
    meta = leer_json(RESULTS / "metricas_finales.json") or {}
    escribir(
        "predicciones.json",
        {"partidos": partidos, "modelo": meta.get("modelo"), "fecha": meta.get("fecha")},
    )
    print(f"  -> {len(partidos)} emparejamientos cargados")


def preparar_factores() -> None:
    df = leer_csv("factores.csv")
    if df is None:
        return
    df = df.sort_values("importancia", ascending=False)
    escribir(
        "factores.json",
        [
            {
                "feature": str(r.feature),
                "importancia": float(r.importancia),
                "seleccionada": bool(r.seleccionada) if "seleccionada" in df.columns else True,
            }
            for r in df.itertuples()
        ],
    )


def preparar_metricas() -> None:
    meta = leer_json(RESULTS / "metricas_finales.json")
    if meta is None:
        return
    escribir("metricas_finales.json", meta)


# ---------------------------------------------------------------- main
def main() -> None:
    print("Integrando resultados del modelo -> App/data/\n")

    preparar_ga()
    preparar_pso()
    preparar_particulas()
    preparar_calibracion()
    preparar_predicciones()
    preparar_factores()
    preparar_metricas()

    print("Generados:")
    for x in ok:
        print(f"  [OK] {x}")
    if not ok:
        print("  (ninguno todavia)")

    if faltan:
        print("\nPendientes (la app los muestra como 'esperando datos'):")
        for x in sorted(set(faltan)):
            print(f"  [--] {x}")

    print("\nListo. Recarga la app para ver los cambios.")


if __name__ == "__main__":
    main()
