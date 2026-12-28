"""Hito 3 - Metricas cuantitativas de filtros sobre todo el dataset.

Para cada registro disponible, aplica los 3 filtros al frame representativo (en
resolucion nativa) y guarda el ruido residual (std del original - filtrado) de cada uno,
para tener numeros concretos ademas de la comparacion visual.

Uso:
    py scripts/hito3_metricas_filtros.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lectura.dataset import build_index  # noqa: E402
from lectura.filtros import FILTROS, ruido_residual  # noqa: E402
from lectura.imagenes import normalize_to_uint8, pick_representative_frame  # noqa: E402
from lectura.log_reader import read_log_file  # noqa: E402

DATA_DIR = ROOT / "data_extracted"
XLSX_PATH = ROOT / "docs" / "DescripcionPosiciones.xlsx"
OUT_PATH = ROOT / "outputs" / "hito3" / "metricas_filtros.csv"


def main() -> None:
    indice = build_index(DATA_DIR, XLSX_PATH)
    disponibles = indice[indice["disponible"]]

    filas = []
    for _, fila in disponibles.iterrows():
        frames = read_log_file(DATA_DIR / fila["archivo_log"])
        frame = pick_representative_frame(frames)
        gray_small = normalize_to_uint8(frame.temperatures)

        registro = {"registro": int(fila["registro"]), "descripcion": fila["descripcion"]}
        for nombre_filtro, fn in FILTROS.items():
            filtrado = fn(gray_small)
            registro[f"residual_{nombre_filtro}"] = ruido_residual(gray_small, filtrado)
        filas.append(registro)

    metricas = pd.DataFrame(filas)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    metricas.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")

    columnas_residual = [f"residual_{n}" for n in FILTROS]
    print(f"Metricas de {len(metricas)} registros guardadas en {OUT_PATH}\n")
    print("Promedio de ruido removido (std) por filtro, sobre todo el dataset:")
    print(metricas[columnas_residual].mean().round(2).to_string())

    ganador_por_registro = metricas[columnas_residual].idxmax(axis=1).str.replace("residual_", "", regex=False)
    print("\nFiltro que mas ruido removio, por cantidad de registros donde 'gano':")
    print(ganador_por_registro.value_counts().to_string())


if __name__ == "__main__":
    main()
