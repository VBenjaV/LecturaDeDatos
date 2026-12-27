"""Hito 2 - Hoja de contacto.

Arma una grilla con un ejemplo de cada tipo de escena (persona de pie, sentada,
silla sola, dos personas, caminando, etc.) para usar directo en la presentacion.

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
from lectura.imagenes import frame_to_image, pick_representative_frame  # noqa: E402
from lectura.log_reader import read_log_file  # noqa: E402

DATA_DIR = ROOT / "data_extracted"
XLSX_PATH = ROOT / "DescripcionPosiciones.xlsx"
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
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.2 * rows))
    axes = axes.flatten() if n > 1 else [axes]

    for ax, (etiqueta, fila) in zip(axes, seleccion):
        frames = read_log_file(DATA_DIR / fila["archivo_log"])
        frame = pick_representative_frame(frames)
        _, color_bgr = frame_to_image(frame)
        color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)
        ax.imshow(color_rgb)
        ax.set_title(f"{etiqueta}\n(registro {int(fila['registro'])})", fontsize=9)
        ax.axis("off")

    for ax in axes[len(seleccion):]:
        ax.axis("off")

    fig.suptitle("Hito 2 - Formacion de imagenes termicas (ejemplos por categoria)", fontsize=12)
    fig.tight_layout()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=150)
    print(f"Hoja de contacto guardada en {OUT_PATH} ({len(seleccion)} categorias)")


if __name__ == "__main__":
    main()
