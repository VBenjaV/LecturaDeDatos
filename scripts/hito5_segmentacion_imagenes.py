"""Hito 5 - Imagenes de segmentacion por registro.

Para cada registro disponible, genera una imagen combinada (original filtrada | threshold
fijo | Otsu+conexas | threshold adaptativo | KMeans | GMM | DBSCAN | watershed) y la
guarda en outputs/hito5/imagenes/ -- para poder revisar manualmente, registro por
registro, como se comporta cada metodo (complementa la comparacion agregada de
hito5_segmentacion_comparada.py, que solo muestra unas pocas escenas de muestra, y las
metricas de hito5_metricas_segmentacion.py).

Uso:
    py scripts/hito5_segmentacion_imagenes.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import cv2
import numpy as np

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
OUT_DIR = ROOT / "outputs" / "hito5" / "imagenes"

UPSCALE = 10
_ALTO_ROTULO = 24

_SANITIZE_RE = re.compile(r"[^A-Za-z0-9_\-]+")

# paleta BGR para distinguir clusters de DBSCAN (se cicla si hay mas clusters que colores)
_PALETA_CLUSTERS = [
    (235, 206, 135),  # celeste
    (203, 192, 255),  # rosa
    (0, 215, 255),  # dorado
    (144, 238, 144),  # verde claro
    (255, 0, 0),  # azul fuerte
    (0, 140, 255),  # naranja
]


def _sanitize(texto: str) -> str:
    texto = texto.encode("ascii", "ignore").decode("ascii")
    return _SANITIZE_RE.sub("_", texto).strip("_") or "sin_descripcion"


def _con_rotulo(img: np.ndarray, texto: str) -> np.ndarray:
    franja = np.zeros((_ALTO_ROTULO, img.shape[1], 3), dtype=np.uint8)
    cv2.putText(franja, texto, (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([franja, img])


def _upscale_mascara(mascara: np.ndarray) -> np.ndarray:
    h, w = mascara.shape
    grande = cv2.resize(mascara, (w * UPSCALE, h * UPSCALE), interpolation=cv2.INTER_NEAREST)
    return cv2.cvtColor(grande, cv2.COLOR_GRAY2BGR)


def _colorear_clusters(gray_shape: tuple[int, int], coords: np.ndarray, etiquetas: np.ndarray) -> np.ndarray:
    """0 = sin candidato (negro), ruido (-1) = gris, cada cluster = un color de la paleta."""
    color = np.zeros((*gray_shape, 3), dtype=np.uint8)
    for (y, x), et in zip(coords, etiquetas):
        if et == -1:
            color[y, x] = (128, 128, 128)
        else:
            color[y, x] = _PALETA_CLUSTERS[et % len(_PALETA_CLUSTERS)]
    h, w = gray_shape
    return cv2.resize(color, (w * UPSCALE, h * UPSCALE), interpolation=cv2.INTER_NEAREST)


def _colorear_watershed(marcadores: np.ndarray) -> np.ndarray:
    """1 = fondo (negro), -1 = borde (blanco), 2.. = cada blob con un color de la paleta."""
    color = np.zeros((*marcadores.shape, 3), dtype=np.uint8)
    color[marcadores == -1] = (255, 255, 255)
    for etiqueta in sorted(set(marcadores.flatten()) - {1, -1}):
        color[marcadores == etiqueta] = _PALETA_CLUSTERS[(etiqueta - 2) % len(_PALETA_CLUSTERS)]
    h, w = marcadores.shape
    return cv2.resize(color, (w * UPSCALE, h * UPSCALE), interpolation=cv2.INTER_NEAREST)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    indice = build_index(DATA_DIR, XLSX_PATH)
    disponibles = indice[indice["disponible"]]

    generadas = 0
    fallidas: list[tuple[int, str]] = []

    for _, fila in disponibles.iterrows():
        try:
            frames = read_log_file(DATA_DIR / fila["archivo_log"])
            frame = pick_representative_frame(frames)
            gray = filtro_gaussiano(normalize_to_uint8(frame.temperatures))

            _, color_original = colorize_small_gray(gray)

            mascara_fijo = segmentar_threshold_fijo(gray)

            mascara_otsu = segmentar_otsu(gray)
            n_blobs = len(componentes_conexas(mascara_otsu))

            mascara_adaptativo = segmentar_threshold_adaptativo(gray)

            mascara_kmeans = segmentar_kmeans(gray)

            mascara_gmm = segmentar_gmm(gray)

            coords, etiquetas_db = segmentar_dbscan(mascara_otsu)
            n_clusters = len(set(etiquetas_db) - {-1})

            marcadores_ws = segmentar_watershed(gray, mascara_otsu)
            n_blobs_ws = len(set(marcadores_ws.flatten()) - {1, -1})

            paneles = [
                _con_rotulo(color_original, "Original (filtrada)"),
                _con_rotulo(_upscale_mascara(mascara_fijo), "Threshold fijo"),
                _con_rotulo(_upscale_mascara(mascara_otsu), f"Otsu+conexas ({n_blobs} blobs)"),
                _con_rotulo(_upscale_mascara(mascara_adaptativo), "Threshold adaptativo"),
                _con_rotulo(_upscale_mascara(mascara_kmeans), "KMeans (k=2)"),
                _con_rotulo(_upscale_mascara(mascara_gmm), "GMM (k=2)"),
                _con_rotulo(_colorear_clusters(gray.shape, coords, etiquetas_db), f"DBSCAN ({n_clusters} clusters)"),
                _con_rotulo(_colorear_watershed(marcadores_ws), f"Watershed ({n_blobs_ws} blobs)"),
            ]
            combinada = cv2.hconcat(paneles)

            nombre = f"{int(fila['registro']):03d}_{_sanitize(str(fila['descripcion']))}.png"
            cv2.imwrite(str(OUT_DIR / nombre), combinada)
            generadas += 1
        except Exception as exc:  # noqa: BLE001 - seguir aunque falle un registro puntual
            fallidas.append((int(fila["registro"]), str(exc)))

    print(f"Imagenes generadas: {generadas} en {OUT_DIR}")
    if fallidas:
        print(f"Registros que fallaron ({len(fallidas)}):")
        for registro, err in fallidas:
            print(f"  registro {registro}: {err}")


if __name__ == "__main__":
    main()
