"""Parser de los archivos LOG*.txt generados por la camara termica + sensor LiDAR.

Cada linea de un LOGxx.txt representa un frame con 4 campos separados por ';':
  1. id de frame (entero)
  2. cabecera del protocolo (bytes en hex, largo variable segun el frame)
  3. 64 distancias LiDAR en milimetros (decimal, grilla 8x8)
  4. 768 valores de temperatura en grados Celsius (grilla 32x24)

768 = 32*24, resolucion propia de un sensor termico tipo MLX90640.
64 = 8*8, resolucion propia de un sensor LiDAR ToF multizona tipo VL53L5CX. Se confirmo
viendo que las distancias bajas (objeto cercano) caen en la misma zona donde la imagen
termica muestra una persona, y que el resto de las celdas lee un valor "sin objetivo"
de ~8000-9300mm (fuera del rango util del sensor, no ruido real).

Nota: el campo 3 originalmente se parseaba como hex (igual que la cabecera) por error;
son milimetros en decimal.
"""
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FRAME_WIDTH = 32
FRAME_HEIGHT = 24
FRAME_PIXELS = FRAME_WIDTH * FRAME_HEIGHT  # 768

LIDAR_WIDTH = 8
LIDAR_HEIGHT = 8
LIDAR_ZONES = LIDAR_WIDTH * LIDAR_HEIGHT  # 64

LOG_FILENAME_RE = re.compile(r"LOG(\d+)\.txt$", re.IGNORECASE)


@dataclass
class Frame:
    frame_id: int
    header: list[int]
    temperatures: np.ndarray  # shape (FRAME_HEIGHT, FRAME_WIDTH), en grados C
    lidar_mm: np.ndarray  # shape (LIDAR_HEIGHT, LIDAR_WIDTH), en milimetros

    @property
    def mean_temp(self) -> float:
        return float(self.temperatures.mean())

    @property
    def min_temp(self) -> float:
        return float(self.temperatures.min())

    @property
    def max_temp(self) -> float:
        return float(self.temperatures.max())


def _parse_line(line: str, source: str, line_no: int) -> Frame:
    fields = line.strip().split(";")
    if len(fields) != 4:
        raise ValueError(f"{source}:{line_no}: se esperaban 4 campos separados por ';', hay {len(fields)}")

    frame_id = int(fields[0].strip())
    header = [int(tok, 16) for tok in fields[1].split()]

    lidar_tokens = fields[2].split()
    if len(lidar_tokens) != LIDAR_ZONES:
        raise ValueError(
            f"{source}:{line_no}: se esperaban {LIDAR_ZONES} distancias LiDAR, hay {len(lidar_tokens)}"
        )
    lidar_mm = np.array(lidar_tokens, dtype=np.float32).reshape(LIDAR_HEIGHT, LIDAR_WIDTH)

    temp_tokens = fields[3].split()
    if len(temp_tokens) != FRAME_PIXELS:
        raise ValueError(
            f"{source}:{line_no}: se esperaban {FRAME_PIXELS} valores de temperatura, hay {len(temp_tokens)}"
        )
    temperatures = np.array(temp_tokens, dtype=np.float32).reshape(FRAME_HEIGHT, FRAME_WIDTH)

    return Frame(frame_id=frame_id, header=header, temperatures=temperatures, lidar_mm=lidar_mm)


def read_log_file(path: str | Path) -> list[Frame]:
    """Lee un LOGxx.txt y devuelve la lista de frames validos que contiene.

    Las lineas que no calzan con el formato esperado se reportan via warnings.warn
    pero no detienen la lectura del resto del archivo.
    """
    path = Path(path)
    frames: list[Frame] = []
    errors: list[str] = []
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line_no, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                frames.append(_parse_line(line, path.name, line_no))
            except ValueError as exc:
                errors.append(str(exc))

    if errors:
        warnings.warn(f"{path.name}: {len(errors)} linea(s) no se pudieron parsear:\n" + "\n".join(errors))
    return frames


def log_number_from_filename(path: str | Path) -> int | None:
    match = LOG_FILENAME_RE.search(Path(path).name)
    return int(match.group(1)) if match else None


def discover_log_files(data_dir: str | Path) -> dict[int, Path]:
    """Mapea numero de LOG -> ruta del archivo, para todos los LOG*.txt en data_dir."""
    data_dir = Path(data_dir)
    result: dict[int, Path] = {}
    for p in sorted(data_dir.glob("LOG*.txt")):
        n = log_number_from_filename(p)
        if n is not None:
            result[n] = p
    return result
