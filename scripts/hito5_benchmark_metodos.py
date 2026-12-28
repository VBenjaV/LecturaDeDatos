"""Hito 5 - Benchmark final: rapidez, peso (memoria) e identificacion por metodo.

Corre los 7 metodos de segmentacion sobre las 137 escenas disponibles y mide, para
cada uno:
  - rapidez: tiempo de ejecucion real (ms/escena), promediado sobre varias repeticiones.
  - peso: memoria pico real usada durante la ejecucion (KB, medida con tracemalloc).
  - identificacion: que tan consistente es el resultado contra Otsu+conexas, tomado como
    metodo de referencia (no hay etiquetas manuales de verdad en este dataset, asi que
    esto mide *consistencia con la referencia*, no "precision" en sentido estricto).
    Para metodos que dan una mascara: 1 - area_diferencia/area_otsu (promedio).
    Para metodos que dan conteo de blobs/clusters: % de escenas con el mismo conteo que
    Otsu+conexas.

Uso:
    py scripts/hito5_benchmark_metodos.py
"""
from __future__ import annotations

import sys
import time
import tracemalloc
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lectura.dataset import build_index  # noqa: E402
from lectura.filtros import filtro_gaussiano  # noqa: E402
from lectura.imagenes import normalize_to_uint8, pick_representative_frame  # noqa: E402
from lectura.log_reader import read_log_file  # noqa: E402
from lectura.segmentacion import (  # noqa: E402
    componentes_conexas,
    segmentar_dbscan,
    segmentar_gmm,
    segmentar_kmeans,
    segmentar_otsu,
    segmentar_threshold_adaptativo,
    segmentar_threshold_fijo,
    segmentar_watershed,
)

DATA_DIR = ROOT / "data_extracted"
XLSX_PATH = ROOT / "docs" / "DescripcionPosiciones.xlsx"
OUT_PATH = ROOT / "outputs" / "hito5" / "benchmark_metodos.csv"
OUT_FIG_PATH = ROOT / "outputs" / "hito5" / "benchmark_metodos.png"

N_REPETICIONES = 20  # las imagenes son chicas (24x32): una sola corrida es muy ruidosa para medir tiempo


def main() -> None:
    indice = build_index(DATA_DIR, XLSX_PATH)
    disponibles = indice[indice["disponible"]]

    # pre-cargar todas las imagenes en memoria (no queremos medir el tiempo de leer el LOG)
    grises = []
    for _, fila in disponibles.iterrows():
        frames = read_log_file(DATA_DIR / fila["archivo_log"])
        frame = pick_representative_frame(frames)
        grises.append(filtro_gaussiano(normalize_to_uint8(frame.temperatures)))

    # Otsu+conexas como referencia para "identificacion"
    areas_otsu = []
    blobs_otsu = []
    mascaras_otsu = []
    for gray in grises:
        m = segmentar_otsu(gray)
        mascaras_otsu.append(m)
        areas_otsu.append(int((m == 255).sum()))
        blobs_otsu.append(len(componentes_conexas(m)))

    def _medir(nombre: str, fn, tipo: str):
        """tipo='mascara' -> fn(gray)->mascara 0/255; tipo='blobs' -> fn(gray, mascara_otsu)->n_blobs."""
        # tiempo + peso (memoria pico de UNA corrida completa sobre todo el dataset)
        tracemalloc.start()
        t0 = time.perf_counter()
        for _ in range(N_REPETICIONES):
            resultados = []
            for i, gray in enumerate(grises):
                if tipo == "mascara":
                    resultados.append(fn(gray))
                else:
                    resultados.append(fn(gray, mascaras_otsu[i]))
        t1 = time.perf_counter()
        _, pico = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        ms_por_escena = (t1 - t0) / N_REPETICIONES / len(grises) * 1000

        if tipo == "mascara":
            areas = [int((r == 255).sum()) for r in resultados]
            dif_prom = sum(abs(a - ao) for a, ao in zip(areas, areas_otsu)) / len(areas)
            area_prom_otsu = sum(areas_otsu) / len(areas_otsu)
            identificacion = max(0.0, 1 - dif_prom / area_prom_otsu) * 100
        else:
            n_blobs = [len(set(r.flatten()) - {1, -1}) if hasattr(r, "flatten") else len(set(r[1]) - {-1}) for r in resultados]
            coincide = sum(1 for n, no in zip(n_blobs, blobs_otsu) if n == no)
            identificacion = coincide / len(n_blobs) * 100

        return {
            "metodo": nombre,
            "tiempo_ms_por_escena": round(ms_por_escena, 4),
            "memoria_pico_kb": round(pico / 1024, 1),
            "identificacion_pct": round(identificacion, 1),
        }

    resultados = [
        _medir("Threshold fijo", segmentar_threshold_fijo, "mascara"),
        _medir("Otsu + conexas", lambda g: segmentar_otsu(g), "mascara"),
        _medir("Threshold adaptativo", segmentar_threshold_adaptativo, "mascara"),
        _medir("KMeans", segmentar_kmeans, "mascara"),
        _medir("GMM", segmentar_gmm, "mascara"),
        _medir("DBSCAN", lambda g, m: segmentar_dbscan(m), "blobs"),
        _medir("Watershed", lambda g, m: segmentar_watershed(g, m), "blobs"),
    ]

    tabla = pd.DataFrame(resultados)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")

    print(f"Benchmark sobre {len(grises)} escenas, {N_REPETICIONES} repeticiones por metodo.\n")
    print(tabla.to_string(index=False))
    print(f"\nGuardado en {OUT_PATH}")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)

    axes[0].barh(tabla["metodo"], tabla["tiempo_ms_por_escena"], color="tab:blue")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("ms/escena (escala log)")
    axes[0].set_title("Rapidez (mas chico = mejor)")

    axes[1].barh(tabla["metodo"], tabla["memoria_pico_kb"], color="tab:orange")
    axes[1].set_xlabel("KB pico")
    axes[1].set_title("Peso / memoria (mas chico = mejor)")

    axes[2].barh(tabla["metodo"], tabla["identificacion_pct"], color="tab:green")
    axes[2].set_xlim(0, 100)
    axes[2].set_xlabel("% (mas alto = mejor)")
    axes[2].set_title("Identificacion\n(consistencia vs Otsu+conexas)")

    fig.suptitle("Hito 5 - Benchmark de metodos de segmentacion (137 escenas)", fontsize=13)
    fig.savefig(OUT_FIG_PATH, dpi=150)
    print(f"Grafico guardado en {OUT_FIG_PATH}")


if __name__ == "__main__":
    main()
