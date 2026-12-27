"""Segmentacion / deteccion de blobs sobre las imagenes ya normalizadas (uint8, 0-255).

Compara 4 enfoques, de mas simple a mas sofisticado:
  - Otsu: umbral automatico por escena (no hay que elegir un corte fijo a mano --
    importante aca porque la temperatura/distancia de fondo cambia entre LOGs).
  - Componentes conexas: sobre la mascara de Otsu, separa blobs y da area/centroide/
    bbox de cada uno (clasico en vision por computadora, sin dependencias nuevas).
  - KMeans: agrupa los pixeles por intensidad en K grupos -- util cuando el corte
    optimo no es un escalon simple (ej. fondo + silla + persona en varios niveles).
  - DBSCAN: agrupa por posicion (y, x) -- no por intensidad -- los pixeles candidatos
    que ya pasaron el umbral de Otsu. Separa blobs cercanos/superpuestos y descarta
    pixeles sueltos de ruido como "outliers" (etiqueta -1) en vez de forzarlos a un grupo.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from sklearn.cluster import DBSCAN, KMeans


def segmentar_otsu(gray: np.ndarray) -> np.ndarray:
    """Mascara binaria (0/255) usando el umbral automatico de Otsu."""
    _, mascara = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return mascara


@dataclass
class Blob:
    area: int
    centroide: tuple[float, float]  # (y, x)
    bbox: tuple[int, int, int, int]  # (y, x, alto, ancho)


def componentes_conexas(mascara: np.ndarray, area_minima: int = 2) -> list[Blob]:
    """Separa una mascara binaria en blobs individuales, descartando los mas chicos
    que area_minima pixeles (ruido residual que sobrevivio al umbral)."""
    n, _, stats, centroides = cv2.connectedComponentsWithStats(mascara, connectivity=8)
    blobs = []
    for i in range(1, n):  # la etiqueta 0 es el fondo
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < area_minima:
            continue
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        cx, cy = centroides[i]
        blobs.append(Blob(area=area, centroide=(float(cy), float(cx)), bbox=(y, x, h, w)))
    return blobs


def segmentar_kmeans(gray: np.ndarray, k: int = 2, random_state: int = 0) -> np.ndarray:
    """Agrupa los pixeles por intensidad en k clusters (KMeans sobre el valor del pixel).

    Devuelve una mascara binaria (0/255): el cluster de mayor intensidad promedio queda
    marcado como "primer plano" (se asume que el blob de interes es el mas brillante,
    igual convencion que en lectura.imagenes).
    """
    pixeles = gray.reshape(-1, 1).astype(np.float32)
    etiquetas = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit_predict(pixeles)
    etiquetas = etiquetas.reshape(gray.shape)

    medias = [gray[etiquetas == i].mean() if np.any(etiquetas == i) else -1.0 for i in range(k)]
    cluster_frente = int(np.argmax(medias))
    return np.where(etiquetas == cluster_frente, 255, 0).astype(np.uint8)


def segmentar_dbscan(
    mascara_candidata: np.ndarray, eps: float = 2.0, min_samples: int = 3
) -> tuple[np.ndarray, np.ndarray]:
    """Clusteriza por posicion (DBSCAN) los pixeles candidatos de una mascara binaria
    (tipicamente la salida de segmentar_otsu).

    Devuelve (coords, etiquetas): coords son las posiciones (y, x) de cada pixel
    candidato, etiquetas es el cluster asignado a cada uno (-1 = ruido/outlier).
    """
    coords = np.column_stack(np.nonzero(mascara_candidata))
    if len(coords) == 0:
        return coords, np.array([], dtype=int)
    etiquetas = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(coords)
    return coords, etiquetas
