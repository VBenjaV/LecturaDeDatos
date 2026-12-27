"""Hito 5 - Galeria de casos donde los metodos de segmentacion difieren.

Junta, en un solo archivo, los registros donde Otsu!=KMeans y/o Otsu+conexas!=DBSCAN
(la gran mayoria de las 137 escenas coinciden siempre, ver hito5_metricas_segmentacion.py),
reusando las imagenes ya generadas por hito5_segmentacion_imagenes.py y agregando una
franja con el numero concreto de la diferencia para cada registro.

Requiere haber corrido antes:
    py scripts/hito5_segmentacion_imagenes.py

Uso:
    py scripts/hito5_casos_divergentes.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

METRICAS_PATH = ROOT / "outputs" / "hito5" / "metricas_segmentacion.csv"
IMAGENES_DIR = ROOT / "outputs" / "hito5" / "imagenes"
OUT_DIR = ROOT / "outputs" / "hito5"

_ALTO_FRANJA = 26
_POR_ARCHIVO = 8  # cuantos registros por galeria, para que cada una se pueda ver legible


def _franja(ancho: int, texto: str) -> np.ndarray:
    franja = np.full((_ALTO_FRANJA, ancho, 3), 255, dtype=np.uint8)
    cv2.putText(franja, texto, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return franja


def _describir_diferencia(fila: pd.Series) -> str:
    partes = []
    if fila["diferencia_area_otsu_kmeans"] > 0:
        partes.append(
            f"Otsu={fila['area_otsu']}px vs KMeans={fila['area_kmeans']}px "
            f"(dif={fila['diferencia_area_otsu_kmeans']}px)"
        )
    if fila["n_blobs_otsu"] != fila["n_clusters_dbscan"]:
        partes.append(
            f"Otsu+conexas={fila['n_blobs_otsu']} blob(s) vs DBSCAN={fila['n_clusters_dbscan']} cluster(s) "
            f"({fila['n_ruido_dbscan']}px marcados como ruido)"
        )
    return " | ".join(partes)


def main() -> None:
    metricas = pd.read_csv(METRICAS_PATH)
    divergentes = metricas[
        (metricas["diferencia_area_otsu_kmeans"] > 0) | (metricas["n_blobs_otsu"] != metricas["n_clusters_dbscan"])
    ].sort_values("registro")

    print(f"Registros donde algun metodo difiere: {len(divergentes)}/{len(metricas)}")

    faltantes = []
    filas_img = []
    for _, fila in divergentes.iterrows():
        candidatos = list(IMAGENES_DIR.glob(f"{int(fila['registro']):03d}_*.png"))
        if not candidatos:
            faltantes.append(int(fila["registro"]))
            continue
        img = cv2.imread(str(candidatos[0]))
        etiqueta = f"Registro {int(fila['registro'])} ({fila['descripcion']}) -- {_describir_diferencia(fila)}"
        filas_img.append((_franja(img.shape[1], etiqueta), img))

    if faltantes:
        print(f"Faltan imagenes para los registros {faltantes} -- corre primero hito5_segmentacion_imagenes.py")

    if not filas_img:
        print("No hay imagenes para armar la galeria.")
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    n_archivos = (len(filas_img) + _POR_ARCHIVO - 1) // _POR_ARCHIVO
    for i in range(n_archivos):
        bloque = filas_img[i * _POR_ARCHIVO : (i + 1) * _POR_ARCHIVO]
        partes = [elem for franja, img in bloque for elem in (franja, img)]
        galeria = cv2.vconcat(partes)
        out_path = OUT_DIR / f"casos_divergentes_{i + 1}.png"
        cv2.imwrite(str(out_path), galeria)
        print(f"Galeria guardada en {out_path} ({len(bloque)} registros, {galeria.shape[0]}x{galeria.shape[1]}px)")


if __name__ == "__main__":
    main()
