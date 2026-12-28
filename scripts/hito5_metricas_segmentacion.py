"""Hito 5 - Metricas cuantitativas de segmentacion sobre todo el dataset.

Para cada registro disponible, aplica los 7 metodos (threshold fijo, Otsu+conexas,
threshold adaptativo, KMeans, GMM, DBSCAN y watershed) al frame representativo
(filtrado con gaussiano) y guarda metricas para comparar donde coinciden y donde se
diferencian los enfoques.

Uso:
    py scripts/hito5_metricas_segmentacion.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lectura.dataset import build_index  # noqa: E402
from lectura.filtros import filtro_gaussiano  # noqa: E402
from lectura.imagenes import normalize_to_uint8, pick_representative_frame  # noqa: E402
from lectura.log_reader import read_log_file  # noqa: E402
from lectura.segmentacion import (  # noqa: E402
    componentes_conexas,
    segmentar_dbscan,
    segmentar_gmm,
    segmentar_kmeans,
    segmentar_otsu,
    segmentar_threshold_adaptativo,
    segmentar_threshold_fijo,
    segmentar_watershed,
)

DATA_DIR = ROOT / "data_extracted"
XLSX_PATH = ROOT / "docs" / "DescripcionPosiciones.xlsx"
OUT_PATH = ROOT / "outputs" / "hito5" / "metricas_segmentacion.csv"


def main() -> None:
    indice = build_index(DATA_DIR, XLSX_PATH)
    disponibles = indice[indice["disponible"]]

    filas = []
    for _, fila in disponibles.iterrows():
        frames = read_log_file(DATA_DIR / fila["archivo_log"])
        frame = pick_representative_frame(frames)
        gray = filtro_gaussiano(normalize_to_uint8(frame.temperatures))

        mascara_fijo = segmentar_threshold_fijo(gray)
        area_fijo = int((mascara_fijo == 255).sum())

        mascara_otsu = segmentar_otsu(gray)
        blobs = componentes_conexas(mascara_otsu)
        area_otsu = int((mascara_otsu == 255).sum())

        mascara_adaptativo = segmentar_threshold_adaptativo(gray)
        area_adaptativo = int((mascara_adaptativo == 255).sum())

        mascara_kmeans = segmentar_kmeans(gray)
        area_kmeans = int((mascara_kmeans == 255).sum())

        mascara_gmm = segmentar_gmm(gray)
        area_gmm = int((mascara_gmm == 255).sum())

        _, etiquetas_db = segmentar_dbscan(mascara_otsu)
        n_clusters_dbscan = len(set(etiquetas_db) - {-1})
        n_ruido_dbscan = int((etiquetas_db == -1).sum())

        marcadores_ws = segmentar_watershed(gray, mascara_otsu)
        n_blobs_watershed = len(set(marcadores_ws.flatten()) - {1, -1})

        filas.append(
            {
                "registro": int(fila["registro"]),
                "descripcion": fila["descripcion"],
                "area_fijo": area_fijo,
                "area_otsu": area_otsu,
                "diferencia_area_fijo_otsu": abs(area_fijo - area_otsu),
                "area_adaptativo": area_adaptativo,
                "diferencia_area_adaptativo_otsu": abs(area_adaptativo - area_otsu),
                "n_blobs_otsu": len(blobs),
                "area_kmeans": area_kmeans,
                "diferencia_area_otsu_kmeans": abs(area_otsu - area_kmeans),
                "area_gmm": area_gmm,
                "diferencia_area_otsu_gmm": abs(area_otsu - area_gmm),
                "n_clusters_dbscan": n_clusters_dbscan,
                "n_ruido_dbscan": n_ruido_dbscan,
                "n_blobs_watershed": n_blobs_watershed,
                "watershed_separo_mas_que_otsu": n_blobs_watershed > len(blobs),
            }
        )

    metricas = pd.DataFrame(filas)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    metricas.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")

    print(f"Metricas de {len(metricas)} registros guardadas en {OUT_PATH}\n")

    print("Threshold fijo vs Otsu (el fijo no se adapta por escena):")
    coinciden_fijo = (metricas["diferencia_area_fijo_otsu"] == 0).sum()
    print(f"  Mascaras identicas en {coinciden_fijo}/{len(metricas)} registros ({coinciden_fijo / len(metricas):.0%})")
    print(f"  Diferencia de area promedio cuando no coinciden: "
          f"{metricas.loc[metricas['diferencia_area_fijo_otsu'] > 0, 'diferencia_area_fijo_otsu'].mean():.1f}px")

    print("\nThreshold adaptativo vs Otsu (corte local vs global):")
    print(f"  Diferencia de area promedio: {metricas['diferencia_area_adaptativo_otsu'].mean():.1f}px")

    print("\nOtsu vs KMeans (deberian coincidir casi siempre en datos bimodales):")
    coinciden = (metricas["diferencia_area_otsu_kmeans"] == 0).sum()
    print(f"  Mascaras identicas en {coinciden}/{len(metricas)} registros ({coinciden / len(metricas):.0%})")
    print(f"  Diferencia de area promedio cuando no coinciden: "
          f"{metricas.loc[metricas['diferencia_area_otsu_kmeans'] > 0, 'diferencia_area_otsu_kmeans'].mean():.1f}px")

    print("\nGMM vs Otsu (asignacion blanda vs corte duro):")
    print(f"  Diferencia de area promedio: {metricas['diferencia_area_otsu_gmm'].mean():.1f}px "
          f"(GMM suele dar areas mas grandes, ver Hito 5)")

    print("\nComponentes conexas vs DBSCAN (numero de blobs/clusters detectados):")
    mismo_conteo = (metricas["n_blobs_otsu"] == metricas["n_clusters_dbscan"]).sum()
    print(f"  Mismo numero de blobs en {mismo_conteo}/{len(metricas)} registros ({mismo_conteo / len(metricas):.0%})")

    print("\nDBSCAN -- registros donde marco ruido (pixeles sueltos descartados):")
    con_ruido = metricas[metricas["n_ruido_dbscan"] > 0]
    print(f"  {len(con_ruido)}/{len(metricas)} registros con al menos 1px de ruido")
    if not con_ruido.empty:
        print(f"  Promedio de ruido quitado en esos casos: {con_ruido['n_ruido_dbscan'].mean():.1f}px")

    print("\nWatershed -- registros donde separo mas blobs que Otsu+conexas (blob fusionado):")
    separo_mas = metricas[metricas["watershed_separo_mas_que_otsu"]]
    print(f"  {len(separo_mas)}/{len(metricas)} registros")
    if not separo_mas.empty:
        print(separo_mas[["registro", "descripcion", "n_blobs_otsu", "n_blobs_watershed"]].to_string(index=False))


if __name__ == "__main__":
    main()
