"""Hito 5 - Comparacion de segmentacion/deteccion de personas.

Compara 3 enfoques sobre las mismas escenas de muestra (ya filtradas con gaussiano,
ver Hito 3, para no segmentar sobre el ruido de patron fijo del sensor):
  - Otsu + componentes conexas: umbral automatico, blobs contados y medidos.
  - KMeans (k=2): agrupa los pixeles por intensidad en "fondo" / "primer plano".
  - DBSCAN: agrupa por posicion los pixeles candidatos de Otsu, separando blobs
    cercanos y marcando pixeles sueltos como ruido (-1).

Uso:
    py scripts/hito5_segmentacion_comparada.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lectura.dataset import build_index  # noqa: E402
from lectura.filtros import filtro_gaussiano  # noqa: E402
from lectura.imagenes import colorize_small_gray, normalize_to_uint8, pick_representative_frame  # noqa: E402
from lectura.log_reader import read_log_file  # noqa: E402
from lectura.segmentacion import componentes_conexas, segmentar_dbscan, segmentar_kmeans, segmentar_otsu  # noqa: E402

DATA_DIR = ROOT / "data_extracted"
XLSX_PATH = ROOT / "DescripcionPosiciones.xlsx"
OUT_PATH = ROOT / "outputs" / "hito5" / "segmentacion_comparada.png"

REGISTROS_MUESTRA = [
    ("Persona de pie", "de pie posic"),
    ("Silla + persona", "silla cuadrante"),
    ("Dos personas estaticas", "M1D"),
]


def _buscar_registro(indice, substring: str):
    disponibles = indice[indice["disponible"]]
    match = disponibles[disponibles["descripcion"].str.contains(substring, case=False, na=False, regex=False)]
    return match.iloc[0] if not match.empty else None


def _label_img_dbscan(shape: tuple[int, int], coords: np.ndarray, etiquetas: np.ndarray) -> np.ndarray:
    """-2 = no candidato (fondo), -1 = ruido, 0..n-1 = cluster. Shiftea +2 para imshow."""
    img = np.full(shape, -2, dtype=int)
    for (y, x), et in zip(coords, etiquetas):
        img[y, x] = et
    return img + 2


def main() -> None:
    indice = build_index(DATA_DIR, XLSX_PATH)

    filas = []
    for etiqueta, substring in REGISTROS_MUESTRA:
        fila = _buscar_registro(indice, substring)
        if fila is not None:
            filas.append((etiqueta, fila))

    fig, axes = plt.subplots(len(filas), 4, figsize=(14, 3.4 * len(filas)), constrained_layout=True)
    if len(filas) == 1:
        axes = axes.reshape(1, -1)

    for row, (etiqueta, fila) in enumerate(filas):
        frames = read_log_file(DATA_DIR / fila["archivo_log"])
        frame = pick_representative_frame(frames)
        gray = filtro_gaussiano(normalize_to_uint8(frame.temperatures))

        _, color_original = colorize_small_gray(gray)
        axes[row, 0].imshow(cv2.cvtColor(color_original, cv2.COLOR_BGR2RGB))
        axes[row, 0].set_title(f"{etiqueta} (registro {int(fila['registro'])})\noriginal (filtrada)", fontsize=9)
        axes[row, 0].axis("off")

        mascara_otsu = segmentar_otsu(gray)
        blobs = componentes_conexas(mascara_otsu)
        area_total = sum(b.area for b in blobs)
        axes[row, 1].imshow(mascara_otsu, cmap="gray")
        axes[row, 1].set_title(f"Otsu + conexas\n{len(blobs)} blob(s), {area_total}px", fontsize=9)
        axes[row, 1].axis("off")

        mascara_kmeans = segmentar_kmeans(gray)
        axes[row, 2].imshow(mascara_kmeans, cmap="gray")
        axes[row, 2].set_title(f"KMeans (k=2)\n{int((mascara_kmeans == 255).sum())}px primer plano", fontsize=9)
        axes[row, 2].axis("off")

        coords, etiquetas_db = segmentar_dbscan(mascara_otsu)
        n_clusters = len(set(etiquetas_db) - {-1})
        n_ruido = int((etiquetas_db == -1).sum())
        label_img = _label_img_dbscan(gray.shape, coords, etiquetas_db)
        axes[row, 3].imshow(label_img, cmap="tab20")
        axes[row, 3].set_title(f"DBSCAN (sobre cand. Otsu)\n{n_clusters} cluster(s), {n_ruido}px ruido", fontsize=9)
        axes[row, 3].axis("off")

    fig.suptitle("Hito 5 - Comparacion de segmentacion (Otsu/conexas, KMeans, DBSCAN)", fontsize=12)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=150)
    print(f"Comparacion guardada en {OUT_PATH} ({len(filas)} registros)")


if __name__ == "__main__":
    main()
