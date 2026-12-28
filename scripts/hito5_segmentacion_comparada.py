"""Hito 5 - Comparacion de segmentacion/deteccion de personas.

Compara 7 enfoques sobre las mismas escenas de muestra (ya filtradas con gaussiano,
ver Hito 3, para no segmentar sobre el ruido de patron fijo del sensor):
  - Threshold fijo: corte manual (ver UMBRAL_FIJO_DEFAULT), igual para todas las escenas.
  - Otsu + componentes conexas: umbral automatico por escena, blobs contados y medidos.
  - Threshold adaptativo: corte recalculado por vecindario local en vez de uno global.
  - KMeans (k=2): agrupa los pixeles por intensidad en "fondo" / "primer plano".
  - GMM: version "blanda" de KMeans (asignacion por probabilidad, no por centroide mas cercano).
  - DBSCAN: agrupa por posicion los pixeles candidatos de Otsu, separando blobs
    cercanos y marcando pixeles sueltos como ruido (-1).
  - Watershed: separa un blob que en realidad son 2 objetos pegados (lo opuesto a lo
    que hace DBSCAN, que tiende a fusionarlos).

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
OUT_PATH = ROOT / "outputs" / "hito5" / "segmentacion_comparada.png"

REGISTROS_MUESTRA = [
    ("Persona de pie", "de pie posic"),
    ("Silla + persona", "silla cuadrante"),
    ("Dos personas estaticas", "M1D"),
    ("Dos personas (blob fusionado)", "J1D5"),
]

# paleta BGR compartida para DBSCAN y watershed (ids >=2 ciclan sobre esta lista)
_PALETA_CLUSTERS = [
    (235, 206, 135),  # celeste
    (203, 192, 255),  # rosa
    (0, 215, 255),  # dorado
    (144, 238, 144),  # verde claro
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


def _rgb_watershed(marcadores: np.ndarray) -> np.ndarray:
    """1=fondo (negro), -1=borde (blanco), 2..=cada blob con un color de la paleta."""
    color = np.zeros((*marcadores.shape, 3), dtype=np.uint8)
    color[marcadores == -1] = (255, 255, 255)
    for etiqueta in sorted(set(marcadores.flatten()) - {1, -1}):
        color[marcadores == etiqueta] = _PALETA_CLUSTERS[(etiqueta - 2) % len(_PALETA_CLUSTERS)]
    return color


def main() -> None:
    indice = build_index(DATA_DIR, XLSX_PATH)

    filas = []
    for etiqueta, substring in REGISTROS_MUESTRA:
        fila = _buscar_registro(indice, substring)
        if fila is not None:
            filas.append((etiqueta, fila))

    fig, axes = plt.subplots(len(filas), 8, figsize=(28, 3.4 * len(filas)), constrained_layout=True)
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

        mascara_fijo = segmentar_threshold_fijo(gray)
        axes[row, 1].imshow(mascara_fijo, cmap="gray")
        axes[row, 1].set_title(f"Threshold fijo\n{int((mascara_fijo == 255).sum())}px primer plano", fontsize=9)
        axes[row, 1].axis("off")

        mascara_otsu = segmentar_otsu(gray)
        blobs = componentes_conexas(mascara_otsu)
        area_total = sum(b.area for b in blobs)
        axes[row, 2].imshow(mascara_otsu, cmap="gray")
        axes[row, 2].set_title(f"Otsu + conexas\n{len(blobs)} blob(s), {area_total}px", fontsize=9)
        axes[row, 2].axis("off")

        mascara_adaptativo = segmentar_threshold_adaptativo(gray)
        axes[row, 3].imshow(mascara_adaptativo, cmap="gray")
        axes[row, 3].set_title(
            f"Threshold adaptativo\n{int((mascara_adaptativo == 255).sum())}px primer plano", fontsize=9
        )
        axes[row, 3].axis("off")

        mascara_kmeans = segmentar_kmeans(gray)
        axes[row, 4].imshow(mascara_kmeans, cmap="gray")
        axes[row, 4].set_title(f"KMeans (k=2)\n{int((mascara_kmeans == 255).sum())}px primer plano", fontsize=9)
        axes[row, 4].axis("off")

        mascara_gmm = segmentar_gmm(gray)
        axes[row, 5].imshow(mascara_gmm, cmap="gray")
        axes[row, 5].set_title(f"GMM (k=2)\n{int((mascara_gmm == 255).sum())}px primer plano", fontsize=9)
        axes[row, 5].axis("off")

        coords, etiquetas_db = segmentar_dbscan(mascara_otsu)
        n_clusters = len(set(etiquetas_db) - {-1})
        n_ruido = int((etiquetas_db == -1).sum())
        label_img = _label_img_dbscan(gray.shape, coords, etiquetas_db)
        axes[row, 6].imshow(label_img, cmap="tab20")
        axes[row, 6].set_title(f"DBSCAN (sobre cand. Otsu)\n{n_clusters} cluster(s), {n_ruido}px ruido", fontsize=9)
        axes[row, 6].axis("off")

        marcadores = segmentar_watershed(gray, mascara_otsu)
        n_blobs_ws = len(set(marcadores.flatten()) - {1, -1})
        axes[row, 7].imshow(_rgb_watershed(marcadores))
        axes[row, 7].set_title(f"Watershed (sobre masc. Otsu)\n{n_blobs_ws} blob(s) separados", fontsize=9)
        axes[row, 7].axis("off")

    fig.suptitle(
        "Hito 5 - Comparacion de segmentacion "
        "(threshold fijo/Otsu/adaptativo, KMeans/GMM, DBSCAN, watershed)",
        fontsize=12,
    )
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=150)
    print(f"Comparacion guardada en {OUT_PATH} ({len(filas)} registros)")


if __name__ == "__main__":
    main()
