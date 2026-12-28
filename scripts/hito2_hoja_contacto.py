"""Hito 2 - Hoja de contacto.

Arma una grilla con un ejemplo de cada tipo de escena (persona de pie, sentada,
silla sola, dos personas, caminando, etc.), mostrando termica y LiDAR lado a lado
para el mismo frame, lista para usar directo en la presentacion.

Uso:
    py scripts/hito2_hoja_contacto.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lectura.dataset import build_index  # noqa: E402
from lectura.imagenes import frame_to_image, frame_to_lidar_image, pick_representative_frame  # noqa: E402
from lectura.log_reader import read_log_file  # noqa: E402

DATA_DIR = ROOT / "data_extracted"
XLSX_PATH = ROOT / "docs" / "DescripcionPosiciones.xlsx"
OUT_PATH = ROOT / "outputs" / "hito2" / "hoja_contacto.png"

# (etiqueta para la figura, substring a buscar en 'descripcion', case-insensitive)
CATEGORIAS = [
    ("Persona de pie", "de pie posic"),
    ("Persona sentada", "sentado posic"),
    ("Silla + persona", "silla cuadrante"),
    ("Dos personas estaticas", "M1D"),
    ("Pie a sentado (transicion)", "pie a sentado"),
    ("Pie a prono (transicion)", "pie a prono"),
    ("Caminando ida y vuelta", "caminando"),
    ("Estatica-dinamica (2 personas)", "din" + "amica"),
]


def _buscar_registro(indice, substring: str):
    disponibles = indice[indice["disponible"]]
    match = disponibles[disponibles["descripcion"].str.contains(substring, case=False, na=False, regex=False)]
    return match.iloc[0] if not match.empty else None


def main() -> None:
    indice = build_index(DATA_DIR, XLSX_PATH)

    seleccion = []
    for etiqueta, substring in CATEGORIAS:
        fila = _buscar_registro(indice, substring)
        if fila is not None:
            seleccion.append((etiqueta, fila))

    n = len(seleccion)
    fig, axes = plt.subplots(n, 2, figsize=(7.5, 3.2 * n), constrained_layout=True)
    if n == 1:
        axes = axes.reshape(1, -1)

    for row, (etiqueta, fila) in enumerate(seleccion):
        frames = read_log_file(DATA_DIR / fila["archivo_log"])
        frame = pick_representative_frame(frames)

        _, color_termica = frame_to_image(frame)
        axes[row, 0].imshow(cv2.cvtColor(color_termica, cv2.COLOR_BGR2RGB))
        axes[row, 0].set_title(f"{etiqueta} (registro {int(fila['registro'])})\ntermica", fontsize=9)
        axes[row, 0].axis("off")

        _, color_lidar = frame_to_lidar_image(frame)
        axes[row, 1].imshow(cv2.cvtColor(color_lidar, cv2.COLOR_BGR2RGB))
        axes[row, 1].set_title("LiDAR", fontsize=9)
        axes[row, 1].axis("off")

    fig.suptitle("Hito 2 - Formacion de imagenes termicas + LiDAR (ejemplos por categoria)", fontsize=12)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=150)
    print(f"Hoja de contacto guardada en {OUT_PATH} ({len(seleccion)} categorias)")


if __name__ == "__main__":
    main()
