"""Hito 4 - Espectros de Fourier sobre imagenes LiDAR.

Misma idea que hito4_espectros_termicos.py pero sobre la grilla LiDAR (8x8, ver Hito 1/2).

Nota importante: a diferencia de la termica (donde el pico dominante se verifico que
corresponde al ruido de patron fijo del sensor, ver Hito 3), ac'a NO se marca un "pico
dominante" como si fuera un hallazgo -- en una grilla de solo 8x8 con manchas no
periodicas, el bin de mayor energia (fuera de DC) suele ser spectral leakage de los
bordes abruptos de una imagen tan chica, no una estructura real. Esta figura sirve para
mostrar la tecnica (FFT2D) aplicada al LiDAR, no para extraer una frecuencia caracteristica.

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
from lectura.fourier import espectro_magnitud, normalizar_espectro  # noqa: E402
from lectura.imagenes import colorize_small_gray, normalize_lidar_to_uint8, pick_representative_frame  # noqa: E402
from lectura.log_reader import read_log_file  # noqa: E402

DATA_DIR = ROOT / "data_extracted"
XLSX_PATH = ROOT / "docs" / "DescripcionPosiciones.xlsx"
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

        axes[row, 1].imshow(esp_norm, cmap="inferno")
        axes[row, 1].set_title("Espectro FFT2D (log)\n(8x8 -- sin picos interpretables, ver nota arriba)", fontsize=9)
        axes[row, 1].axis("off")

    fig.suptitle("Hito 4 - Espectros de Fourier sobre imagenes LiDAR", fontsize=12)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=150)
    print(f"Espectros LiDAR guardados en {OUT_PATH} ({len(filas)} registros)")


if __name__ == "__main__":
    main()
