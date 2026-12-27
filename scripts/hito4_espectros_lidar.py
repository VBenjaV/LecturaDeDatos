"""Hito 4 - Espectros de Fourier sobre imagenes LiDAR.

Misma idea que hito4_espectros_termicos.py pero sobre la grilla LiDAR (8x8, ver Hito 1/2).

Nota: la resolucion nativa del LiDAR es muy chica (8x8), asi que el espectro resultante
tiene muy pocos bins de frecuencia -- sirve para mostrar la tecnica aplicada al LiDAR,
no para un analisis de frecuencia fino como el que se puede hacer con la termica (32x24).

Uso:
    py scripts/hito4_espectros_lidar.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lectura.dataset import build_index  # noqa: E402
from lectura.fourier import espectro_magnitud, frecuencia_dominante, normalizar_espectro  # noqa: E402
from lectura.imagenes import colorize_small_gray, normalize_lidar_to_uint8, pick_representative_frame  # noqa: E402
from lectura.log_reader import read_log_file  # noqa: E402

DATA_DIR = ROOT / "data_extracted"
XLSX_PATH = ROOT / "DescripcionPosiciones.xlsx"
OUT_PATH = ROOT / "outputs" / "hito4" / "espectros_lidar.png"

REGISTROS_MUESTRA = [
    ("Persona de pie", "de pie posic"),
    ("Silla + persona", "silla cuadrante"),
    ("Dos personas estaticas", "M1D"),
]


def _buscar_registro(indice, substring: str):
    disponibles = indice[indice["disponible"]]
    match = disponibles[disponibles["descripcion"].str.contains(substring, case=False, na=False, regex=False)]
    return match.iloc[0] if not match.empty else None


def main() -> None:
    indice = build_index(DATA_DIR, XLSX_PATH)

    filas = []
    for etiqueta, substring in REGISTROS_MUESTRA:
        fila = _buscar_registro(indice, substring)
        if fila is not None:
            filas.append((etiqueta, fila))

    fig, axes = plt.subplots(len(filas), 2, figsize=(7.5, 3.4 * len(filas)), constrained_layout=True)
    if len(filas) == 1:
        axes = axes.reshape(1, -1)

    for row, (etiqueta, fila) in enumerate(filas):
        frames = read_log_file(DATA_DIR / fila["archivo_log"])
        frame = pick_representative_frame(frames)
        gray_small = normalize_lidar_to_uint8(frame.lidar_mm)

        _, color_original = colorize_small_gray(gray_small, upscale=30)
        axes[row, 0].imshow(cv2.cvtColor(color_original, cv2.COLOR_BGR2RGB))
        axes[row, 0].set_title(f"{etiqueta} (registro {int(fila['registro'])})\nimagen LiDAR", fontsize=9)
        axes[row, 0].axis("off")

        esp = espectro_magnitud(gray_small)
        esp_norm = normalizar_espectro(esp)
        fy, fx = frecuencia_dominante(esp)
        h, w = gray_small.shape
        cy, cx = h // 2, w // 2

        axes[row, 1].imshow(esp_norm, cmap="viridis")
        axes[row, 1].scatter([cx + fx], [cy + fy], s=60, facecolors="none", edgecolors="red")
        axes[row, 1].set_title(f"Espectro FFT2D (log)\npico dominante en ({fy}, {fx})", fontsize=9)
        axes[row, 1].axis("off")

    fig.suptitle("Hito 4 - Espectros de Fourier sobre imagenes LiDAR", fontsize=12)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=150)
    print(f"Espectros LiDAR guardados en {OUT_PATH} ({len(filas)} registros)")


if __name__ == "__main__":
    main()
