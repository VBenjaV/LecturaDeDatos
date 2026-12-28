"""Hito 4 - Espectros de Fourier sobre imagenes termicas.

Para un puñado de registros representativos, muestra la imagen original junto a su
espectro de magnitud (FFT2D, escala log, centrado), marcando el pico dominante -- que
en este dataset corresponde al ruido de patron fijo del sensor identificado en el Hito 3.

Nota: no hay datos LiDAR en lo entregado (ver DescripcionPosiciones.xlsx /
MedicionesPreliminares.rar), asi que este hito cubre unicamente el lado termico.

Uso:
    py scripts/hito4_espectros_termicos.py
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
from lectura.imagenes import colorize_small_gray, normalize_to_uint8, pick_representative_frame  # noqa: E402
from lectura.log_reader import read_log_file  # noqa: E402

DATA_DIR = ROOT / "data_extracted"
XLSX_PATH = ROOT / "docs" / "DescripcionPosiciones.xlsx"
OUT_PATH = ROOT / "outputs" / "hito4" / "espectros_termicos.png"

# mismas categorias de muestra usadas en los hitos 2 y 3, para que las figuras sean comparables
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

    fig, axes = plt.subplots(len(filas), 2, figsize=(7.5, 3.4 * len(filas)))
    if len(filas) == 1:
        axes = axes.reshape(1, -1)

    for row, (etiqueta, fila) in enumerate(filas):
        frames = read_log_file(DATA_DIR / fila["archivo_log"])
        frame = pick_representative_frame(frames)
        gray_small = normalize_to_uint8(frame.temperatures)

        _, color_original = colorize_small_gray(gray_small)
        axes[row, 0].imshow(cv2.cvtColor(color_original, cv2.COLOR_BGR2RGB))
        axes[row, 0].set_title(f"{etiqueta} (registro {int(fila['registro'])})\nimagen termica", fontsize=9)
        axes[row, 0].axis("off")

        esp = espectro_magnitud(gray_small)
        esp_norm = normalizar_espectro(esp)
        fy, fx = frecuencia_dominante(esp)
        h, w = gray_small.shape
        cy, cx = h // 2, w // 2

        axes[row, 1].imshow(esp_norm, cmap="inferno")
        axes[row, 1].scatter([cx + fx], [cy + fy], s=60, facecolors="none", edgecolors="red")
        periodo = f"{w / abs(fx):.1f} col" if fx != 0 else f"{h / abs(fy):.1f} fil"
        axes[row, 1].set_title(f"Espectro FFT2D (log)\npico dominante ~ periodo {periodo}", fontsize=9)
        axes[row, 1].axis("off")

    fig.suptitle("Hito 4 - Espectros de Fourier sobre imagenes termicas", fontsize=12)
    fig.tight_layout()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=150)
    print(f"Espectros guardados en {OUT_PATH} ({len(filas)} registros)")


if __name__ == "__main__":
    main()
