"""Hito 4 - Efecto del filtrado (Hito 3) sobre el espectro de Fourier.

Cierra el lazo entre el Hito 3 y el Hito 4: toma el pico de ruido dominante que
identifica frecuencia_dominante() sobre la imagen original, y mide cuanto baja su
magnitud en el espectro de la imagen ya filtrada con gaussiano (el filtro que mejor
suprimio visualmente el bandeo en la comparacion del Hito 3).

Uso:
    py scripts/hito4_espectro_filtrado.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lectura.dataset import build_index  # noqa: E402
from lectura.filtros import filtro_gaussiano  # noqa: E402
from lectura.fourier import espectro_magnitud, frecuencia_dominante, normalizar_espectro  # noqa: E402
from lectura.imagenes import colorize_small_gray, normalize_to_uint8, pick_representative_frame  # noqa: E402
from lectura.log_reader import read_log_file  # noqa: E402

DATA_DIR = ROOT / "data_extracted"
XLSX_PATH = ROOT / "docs" / "DescripcionPosiciones.xlsx"
OUT_PATH = ROOT / "outputs" / "hito4" / "espectro_filtrado.png"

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

    fig, axes = plt.subplots(len(filas), 4, figsize=(14, 3.4 * len(filas)))
    if len(filas) == 1:
        axes = axes.reshape(1, -1)

    for row, (etiqueta, fila) in enumerate(filas):
        frames = read_log_file(DATA_DIR / fila["archivo_log"])
        frame = pick_representative_frame(frames)
        original = normalize_to_uint8(frame.temperatures)
        filtrada = filtro_gaussiano(original)

        esp_original = espectro_magnitud(original)
        esp_filtrada = espectro_magnitud(filtrada)

        fy, fx = frecuencia_dominante(esp_original)
        h, w = original.shape
        cy, cx = h // 2, w // 2
        mag_antes = float(esp_original[cy + fy, cx + fx])
        mag_despues = float(esp_filtrada[cy + fy, cx + fx])
        reduccion_pct = (1 - mag_despues / mag_antes) * 100 if mag_antes else 0.0

        _, color_original = colorize_small_gray(original)
        _, color_filtrada = colorize_small_gray(filtrada)

        axes[row, 0].imshow(cv2.cvtColor(color_original, cv2.COLOR_BGR2RGB))
        axes[row, 0].set_title(f"{etiqueta} (registro {int(fila['registro'])})\noriginal", fontsize=9)
        axes[row, 0].axis("off")

        axes[row, 1].imshow(normalizar_espectro(esp_original), cmap="inferno")
        axes[row, 1].scatter([cx + fx], [cy + fy], s=60, facecolors="none", edgecolors="red")
        axes[row, 1].set_title(f"espectro original\nmagnitud pico = {mag_antes:.1f}", fontsize=9)
        axes[row, 1].axis("off")

        axes[row, 2].imshow(cv2.cvtColor(color_filtrada, cv2.COLOR_BGR2RGB))
        axes[row, 2].set_title("filtrada (gaussiano)", fontsize=9)
        axes[row, 2].axis("off")

        axes[row, 3].imshow(normalizar_espectro(esp_filtrada), cmap="inferno")
        axes[row, 3].scatter([cx + fx], [cy + fy], s=60, facecolors="none", edgecolors="red")
        axes[row, 3].set_title(f"espectro filtrado\nmagnitud pico = {mag_despues:.1f} (-{reduccion_pct:.0f}%)", fontsize=9)
        axes[row, 3].axis("off")

    fig.suptitle("Hito 4 - El filtrado del Hito 3 suprime el pico de ruido en el espectro", fontsize=12)
    fig.tight_layout()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=150)
    print(f"Figura guardada en {OUT_PATH} ({len(filas)} registros)")


if __name__ == "__main__":
    main()
