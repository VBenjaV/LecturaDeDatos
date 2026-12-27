"""Formacion de imagenes a partir de las grillas de temperatura (24x32) de la camara termica.

La grilla cruda es muy chica para mirarla directo, asi que cada imagen se arma en 3 pasos:
  1. normalizar la temperatura a 0-255 (uint8), recortando percentiles extremos
  2. reescalar (upscale) con interpolacion cubica para que se vea nitida
  3. aplicar un mapa de color tipo "termico" para la version de presentacion
"""
from __future__ import annotations

import numpy as np
import cv2

from .log_reader import Frame

DEFAULT_COLORMAP = cv2.COLORMAP_INFERNO
DEFAULT_UPSCALE = 10
DEFAULT_CLIP_PERCENTILES = (1, 99)


def normalize_to_uint8(
    temps: np.ndarray,
    vmin: float | None = None,
    vmax: float | None = None,
    clip_percentiles: tuple[float, float] = DEFAULT_CLIP_PERCENTILES,
) -> np.ndarray:
    """Escala una grilla de temperaturas a uint8 (0-255).

    Por defecto recorta en los percentiles 1-99 antes de escalar: la camara trae
    pixeles muertos/outliers puntuales (se vieron valores de cientos de grados en
    el dataset) que si no se recortan arruinan el contraste de toda la imagen.
    """
    if vmin is None or vmax is None:
        lo, hi = np.percentile(temps, clip_percentiles)
        vmin = lo if vmin is None else vmin
        vmax = hi if vmax is None else vmax

    if vmax <= vmin:
        vmax = vmin + 1.0

    clipped = np.clip(temps, vmin, vmax)
    scaled = (clipped - vmin) / (vmax - vmin) * 255.0
    return scaled.astype(np.uint8)


def temperature_to_image(
    temps: np.ndarray,
    upscale: int = DEFAULT_UPSCALE,
    colormap: int | None = DEFAULT_COLORMAP,
    vmin: float | None = None,
    vmax: float | None = None,
    clip_percentiles: tuple[float, float] = DEFAULT_CLIP_PERCENTILES,
) -> tuple[np.ndarray, np.ndarray]:
    """Convierte una grilla de temperaturas en (imagen_gris, imagen_color).

    imagen_gris: uint8 de 1 canal, ya reescalada - es la que se usa como entrada
    para los filtros del Hito 3.
    imagen_color: BGR con el colormap aplicado, pensada para presentacion.
    """
    gray_small = normalize_to_uint8(temps, vmin=vmin, vmax=vmax, clip_percentiles=clip_percentiles)
    return colorize_small_gray(gray_small, upscale=upscale, colormap=colormap)


def colorize_small_gray(
    gray_small: np.ndarray,
    upscale: int = DEFAULT_UPSCALE,
    colormap: int | None = DEFAULT_COLORMAP,
) -> tuple[np.ndarray, np.ndarray]:
    """Reescala y colorea una imagen uint8 ya normalizada a resolucion nativa (24x32).

    Se expone aparte de temperature_to_image para que el Hito 3 pueda filtrar en
    resolucion nativa (donde el kernel realmente cubre varios pixeles del sensor)
    y despues mostrar el resultado con el mismo upscale/colormap que la version sin filtrar.
    """
    h, w = gray_small.shape
    gray = cv2.resize(gray_small, (w * upscale, h * upscale), interpolation=cv2.INTER_CUBIC)
    color = cv2.applyColorMap(gray, colormap) if colormap is not None else cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    return gray, color


def frame_to_image(frame: Frame, **kwargs) -> tuple[np.ndarray, np.ndarray]:
    return temperature_to_image(frame.temperatures, **kwargs)


def pick_representative_frame(frames: list[Frame]) -> Frame:
    """Elige el frame mas representativo de una secuencia: el de mayor contraste
    (desvio estandar mas alto), que suele ser el que muestra mejor al sujeto
    diferenciado del fondo (frames de transicion al inicio/fin suelen ser planos)."""
    return max(frames, key=lambda f: float(f.temperatures.std()))
