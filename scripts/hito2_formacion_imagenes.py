"""Hito 2 - Formacion de imagenes.

Para cada registro disponible (ver Hito 1), arma la imagen termica + la imagen LiDAR
del frame mas representativo de su secuencia (mismo frame para ambos sensores), las
pega lado a lado con un rotulo, y la guarda en outputs/hito2/imagenes/.

Uso:
    py scripts/hito2_formacion_imagenes.py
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
from lectura.imagenes import frame_to_image, frame_to_lidar_image, pick_representative_frame  # noqa: E402
from lectura.log_reader import read_log_file  # noqa: E402

_ALTO_ROTULO = 24


def _con_rotulo(img: np.ndarray, texto: str) -> np.ndarray:
    franja = np.zeros((_ALTO_ROTULO, img.shape[1], 3), dtype=np.uint8)
    cv2.putText(franja, texto, (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([franja, img])

DATA_DIR = ROOT / "data_extracted"
XLSX_PATH = ROOT / "docs" / "DescripcionPosiciones.xlsx"
OUT_DIR = ROOT / "outputs" / "hito2" / "imagenes"

_SANITIZE_RE = re.compile(r"[^A-Za-z0-9_\-]+")


def _sanitize(texto: str) -> str:
    texto = texto.encode("ascii", "ignore").decode("ascii")
    return _SANITIZE_RE.sub("_", texto).strip("_") or "sin_descripcion"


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
            _, color_termica = frame_to_image(frame)
            _, color_lidar = frame_to_lidar_image(frame)
            combinada = cv2.hconcat([_con_rotulo(color_termica, "Termica"), _con_rotulo(color_lidar, "LiDAR")])
            nombre = f"{int(fila['registro']):03d}_{_sanitize(str(fila['descripcion']))}.png"
            cv2.imwrite(str(OUT_DIR / nombre), combinada)
            generadas += 1
        except Exception as exc:  # noqa: BLE001 - queremos seguir aunque falle un registro puntual
            fallidas.append((int(fila["registro"]), str(exc)))

    print(f"Imagenes generadas: {generadas} en {OUT_DIR}")
    if fallidas:
        print(f"Registros que fallaron ({len(fallidas)}):")
        for registro, err in fallidas:
            print(f"  registro {registro}: {err}")


if __name__ == "__main__":
    main()
