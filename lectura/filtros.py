"""Filtros espaciales sobre las imagenes termicas ya normalizadas a uint8 (ver lectura.imagenes).

Se eligieron 3 filtros con distinto compromiso ruido/bordes, pensados para el patron de
ruido fijo tipo tablero de ajedrez que trae el sensor (ver Hito 2):
  - Gaussiano: suavizado lineal, barato, pero difumina tambien los bordes del sujeto.
  - Mediana: no lineal, muy efectivo contra ruido impulsivo/alta frecuencia como el FPN
    del sensor, conserva mejor los bordes que el Gaussiano.
  - Bilateral: suaviza preservando bordes (pondera por cercania espacial Y por similitud
    de intensidad), el mas caro de los tres.
"""
from __future__ import annotations

import cv2
import numpy as np


def filtro_gaussiano(img: np.ndarray, ksize: int = 7, sigma: float = 0.0) -> np.ndarray:
    return cv2.GaussianBlur(img, (ksize, ksize), sigma)


def filtro_mediana(img: np.ndarray, ksize: int = 7) -> np.ndarray:
    return cv2.medianBlur(img, ksize)


def filtro_bilateral(img: np.ndarray, d: int = 9, sigma_color: float = 50.0, sigma_space: float = 50.0) -> np.ndarray:
    return cv2.bilateralFilter(img, d, sigma_color, sigma_space)


FILTROS = {
    "gaussiano": filtro_gaussiano,
    "mediana": filtro_mediana,
    "bilateral": filtro_bilateral,
}


def ruido_residual(original: np.ndarray, filtrado: np.ndarray) -> float:
    """Desvio estandar del residuo (original - filtrado): proxy simple de cuanto ruido de
    alta frecuencia removio el filtro (mas alto = removio mas detalle/ruido de la imagen)."""
    return float((original.astype(np.float32) - filtrado.astype(np.float32)).std())
