"""Segmentacion / deteccion de blobs sobre las imagenes ya normalizadas (uint8, 0-255).

Compara 8 enfoques, de mas simple a mas sofisticado:
  - Threshold fijo: un corte manual, igual para todas las escenas (ver mas abajo por que
    no alcanza con esto solo).
  - Otsu: umbral automatico por escena (no hay que elegir un corte fijo a mano --
    importante aca porque la temperatura/distancia de fondo cambia entre LOGs: en este
    dataset el umbral optimo de Otsu va de 83 a 143 segun la escena, std=11).
  - Threshold adaptativo: como Otsu pero el corte se recalcula por vecindario local en
    vez de uno solo global por imagen -- relevante si hay gradientes de fondo dentro de
    una misma escena (ac'a el fondo es bastante uniforme, asi que no debería aportar mucho).
  - Componentes conexas: sobre la mascara de Otsu, separa blobs y da area/centroide/
    bbox de cada uno (clasico en vision por computadora, sin dependencias nuevas).
  - KMeans: agrupa los pixeles por intensidad en K grupos -- util cuando el corte
    optimo no es un escalon simple (ej. fondo + silla + persona en varios niveles).
  - GMM: version "blanda" de KMeans (en vez de asignar cada pixel a un cluster duro,
    modela cada grupo como una gaussiana y asigna por probabilidad).
  - DBSCAN: agrupa por posicion (y, x) -- no por intensidad -- los pixeles candidatos
    que ya pasaron el umbral de Otsu. Separa blobs cercanos/superpuestos y descarta
    pixeles sueltos de ruido como "outliers" (etiqueta -1) en vez de forzarlos a un grupo.
  - Watershed: al reves que DBSCAN -- en vez de fusionar blobs cercanos, separa un blob
    que en realidad son dos objetos pegados, usando la transformada de distancia para
    proponer un "centro" por objeto y dejando que cada uno crezca hasta el borde real.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.mixture import GaussianMixture

ADAPTATIVO_BLOCK_SIZE_DEFAULT = 9
ADAPTATIVO_C_DEFAULT = -4

# media del umbral que elige Otsu sobre las 137 escenas del dataset (ver Hito 5) --
# representa "lo que alguien elegiria a mano" mirando unas pocas imagenes de ejemplo.
UMBRAL_FIJO_DEFAULT = 116


def segmentar_threshold_fijo(gray: np.ndarray, umbral: int = UMBRAL_FIJO_DEFAULT) -> np.ndarray:
    """Mascara binaria (0/255) con un corte fijo, igual para todas las escenas.

    A diferencia de Otsu, no se adapta a la temperatura/distancia de fondo de cada
    escena en particular -- el mismo corte puede quedar perfecto en una escena y fallar
    completamente en otra donde el fondo esta mas caliente o mas frio.
    """
    _, mascara = cv2.threshold(gray, umbral, 255, cv2.THRESH_BINARY)
    return mascara


def segmentar_otsu(gray: np.ndarray) -> np.ndarray:
    """Mascara binaria (0/255) usando el umbral automatico de Otsu."""
    _, mascara = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return mascara


def segmentar_threshold_adaptativo(
    gray: np.ndarray,
    block_size: int = ADAPTATIVO_BLOCK_SIZE_DEFAULT,
    c: int = ADAPTATIVO_C_DEFAULT,
) -> np.ndarray:
    """Mascara binaria (0/255) con un corte que se recalcula por vecindario local
    (media gaussiana de cada bloque de block_size x block_size, menos c)."""
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block_size, c
    )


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


def segmentar_gmm(gray: np.ndarray, k: int = 2, random_state: int = 0) -> np.ndarray:
    """Igual que segmentar_kmeans pero con un Gaussian Mixture Model: cada cluster se
    modela como una gaussiana y el pixel se asigna al componente mas probable, en vez
    de al centroide mas cercano (asignacion "blanda" en lugar de "dura")."""
    pixeles = gray.reshape(-1, 1).astype(np.float32)
    etiquetas = GaussianMixture(n_components=k, random_state=random_state).fit_predict(pixeles)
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


def segmentar_watershed(gray: np.ndarray, mascara: np.ndarray) -> np.ndarray:
    """Separa los blobs de una mascara binaria con watershed, para el caso en que dos
    objetos pegados deberian quedar como blobs distintos (lo opuesto a lo que hace
    DBSCAN, que en esos casos tiende a fusionarlos en un solo cluster -- ver Hito 5).

    Devuelve una imagen de etiquetas (int32) del mismo shape que gray: 1 = fondo,
    2.. = cada blob separado, -1 = borde entre blobs (convencion de cv2.watershed).
    """
    distancia = cv2.distanceTransform(mascara, cv2.DIST_L2, 5)
    if distancia.max() <= 0:
        return np.ones(gray.shape, dtype=np.int32)

    _, semillas = cv2.threshold(distancia, 0.5 * distancia.max(), 255, cv2.THRESH_BINARY)
    semillas = semillas.astype(np.uint8)

    _, marcadores = cv2.connectedComponents(semillas)
    marcadores = marcadores + 1  # watershed reserva la etiqueta 0 para "region desconocida"

    # "desconocido" = desde las semillas hasta el borde dilatado de la mascara -- es la
    # region que watershed tiene que resolver haciendo crecer cada semilla (si restamos
    # la mascara en vez de las semillas, el interior del blob que no es semilla queda mal
    # etiquetado como fondo y watershed no llega a separar nada).
    fondo_seguro = cv2.dilate(mascara, np.ones((3, 3), np.uint8), iterations=1)
    desconocido = cv2.subtract(fondo_seguro, semillas)
    marcadores[desconocido == 255] = 0

    gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    cv2.watershed(gray_bgr, marcadores)
    return marcadores
