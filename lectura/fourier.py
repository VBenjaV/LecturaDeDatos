"""Analisis en el dominio de la frecuencia (FFT 2D) de las imagenes termicas.

Se trabaja sobre la grilla nativa del sensor (24x32, ver lectura.imagenes) para que los
picos de frecuencia se puedan interpretar directamente en pixeles del sensor -- en
particular el ruido de patron fijo columna a columna que se identifico en el Hito 3.
"""
from __future__ import annotations

import numpy as np


def espectro_magnitud(img: np.ndarray) -> np.ndarray:
    """FFT2D centrada (DC al medio) en escala log, para visualizar sin que la componente
    DC opaque el resto del espectro."""
    f = np.fft.fft2(img.astype(np.float32))
    fshift = np.fft.fftshift(f)
    magnitud = np.abs(fshift)
    return np.log1p(magnitud)


def normalizar_espectro(espectro_log: np.ndarray) -> np.ndarray:
    """Escala un espectro log a uint8 (0-255) para poder guardarlo/mostrarlo como imagen."""
    lo, hi = float(espectro_log.min()), float(espectro_log.max())
    if hi <= lo:
        hi = lo + 1.0
    return ((espectro_log - lo) / (hi - lo) * 255.0).astype(np.uint8)


def frecuencia_dominante(espectro_log: np.ndarray, excluir_dc: int = 1) -> tuple[int, int]:
    """Coordenada (fy, fx) del pico de magnitud mas alto, relativa al centro (frecuencia 0),
    excluyendo un entorno de 'excluir_dc' pixeles alrededor de la propia componente DC."""
    h, w = espectro_log.shape
    cy, cx = h // 2, w // 2
    tmp = espectro_log.copy()
    tmp[cy - excluir_dc : cy + excluir_dc + 1, cx - excluir_dc : cx + excluir_dc + 1] = -np.inf
    fy, fx = np.unravel_index(np.argmax(tmp), tmp.shape)
    return int(fy - cy), int(fx - cx)
