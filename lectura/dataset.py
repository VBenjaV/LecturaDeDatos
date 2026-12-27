"""Cruce entre la hoja de posiciones y los archivos LOGxx.txt disponibles,
para obtener un indice unico: registro -> escena -> archivo -> cantidad de frames."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .log_reader import discover_log_files, read_log_file
from .posiciones import load_positions


def build_index(data_dir: str | Path, xlsx_path: str | Path) -> pd.DataFrame:
    """Devuelve una tabla con una fila por registro de la hoja de posiciones, agregando:
      - archivo_path: ruta al LOGxx.txt si existe
      - n_frames: cantidad de frames que contiene ese archivo (None si no existe)
      - disponible: si el archivo fisico existe en data_dir
    """
    posiciones = load_positions(xlsx_path)
    archivos = discover_log_files(data_dir)

    def _frame_count(log_number):
        path = archivos.get(log_number)
        if path is None:
            return None
        return len(read_log_file(path))

    posiciones = posiciones.copy()
    posiciones["archivo_log"] = posiciones["log_number"].map(lambda n: archivos[n].name if n in archivos else None)
    posiciones["disponible"] = posiciones["log_number"].map(lambda n: n in archivos)
    posiciones["n_frames"] = posiciones["log_number"].map(_frame_count)
    return posiciones


def logs_sin_registro(data_dir: str | Path, xlsx_path: str | Path) -> list[int]:
    """Numeros de LOGxx.txt presentes en data_dir que no aparecen referenciados en el xlsx."""
    posiciones = load_positions(xlsx_path)
    referenciados = set(posiciones["log_number"].dropna().astype(int))
    disponibles = set(discover_log_files(data_dir).keys())
    return sorted(disponibles - referenciados)
