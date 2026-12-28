"""Hito 3 - Comparacion visual de filtros.

Para un puñado de registros representativos, muestra la imagen original junto a las
3 versiones filtradas (gaussiano, mediana, bilateral), todas aplicadas en resolucion
nativa del sensor (ver lectura.filtros) y coloreadas igual para que la comparacion sea justa.

Uso:
    py scripts/hito3_comparacion_filtros.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lectura.dataset import build_index  # noqa: E402
from lectura.filtros import FILTROS, ruido_residual  # noqa: E402
from lectura.imagenes import colorize_small_gray, normalize_to_uint8, pick_representative_frame  # noqa: E402
from lectura.log_reader import read_log_file  # noqa: E402

DATA_DIR = ROOT / "data_extracted"
XLSX_PATH = ROOT / "docs" / "DescripcionPosiciones.xlsx"
OUT_PATH = ROOT / "outputs" / "hito3" / "comparacion_filtros.png"

# (etiqueta, substring a buscar en 'descripcion')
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

    columnas = ["Original"] + list(FILTROS.keys())
    fig, axes = plt.subplots(len(filas), len(columnas), figsize=(3.6 * len(columnas), 3.2 * len(filas)))
    if len(filas) == 1:
        axes = axes.reshape(1, -1)

    for row, (etiqueta, fila) in enumerate(filas):
        frames = read_log_file(DATA_DIR / fila["archivo_log"])
        frame = pick_representative_frame(frames)
        gray_small = normalize_to_uint8(frame.temperatures)

        _, color_original = colorize_small_gray(gray_small)
        axes[row, 0].imshow(cv2.cvtColor(color_original, cv2.COLOR_BGR2RGB))
        axes[row, 0].set_title(f"{etiqueta}\nOriginal (registro {int(fila['registro'])})", fontsize=9)
        axes[row, 0].axis("off")

        for col, nombre_filtro in enumerate(FILTROS.keys(), start=1):
            fn = FILTROS[nombre_filtro]
            filtrado_small = fn(gray_small)
            _, color_filtrado = colorize_small_gray(filtrado_small)
            residual = ruido_residual(gray_small, filtrado_small)

            axes[row, col].imshow(cv2.cvtColor(color_filtrado, cv2.COLOR_BGR2RGB))
            axes[row, col].set_title(f"{nombre_filtro}\nruido removido (std) = {residual:.1f}", fontsize=9)
            axes[row, col].axis("off")

    fig.suptitle("Hito 3 - Comparacion de filtros sobre imagenes termicas", fontsize=12)
    fig.tight_layout()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=150)
    print(f"Comparacion guardada en {OUT_PATH} ({len(filas)} registros x {len(columnas)} columnas)")


if __name__ == "__main__":
    main()
