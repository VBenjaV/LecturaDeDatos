"""Hito 1 - Lectura de datos.

Arma el indice unificado (posiciones <-> archivos LOGxx.txt), lo guarda en
outputs/hito1/indice_registros.csv y muestra un resumen de cobertura/calidad.

Uso:
    py scripts/hito1_lectura_datos.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lectura.dataset import build_index, logs_sin_registro  # noqa: E402
from lectura.log_reader import read_log_file  # noqa: E402

DATA_DIR = ROOT / "data_extracted"
XLSX_PATH = ROOT / "docs" / "DescripcionPosiciones.xlsx"
OUT_DIR = ROOT / "outputs" / "hito1"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    indice = build_index(DATA_DIR, XLSX_PATH)
    indice.to_csv(OUT_DIR / "indice_registros.csv", index=False, encoding="utf-8-sig")

    total = len(indice)
    disponibles = int(indice["disponible"].sum())
    sospechosos = int(indice["sospechoso"].sum())
    total_frames = int(indice["n_frames"].dropna().sum())
    huerfanos = logs_sin_registro(DATA_DIR, XLSX_PATH)

    print(f"Registros en la hoja de posiciones: {total}")
    print(f"Registros con archivo LOG disponible: {disponibles} ({disponibles / total:.0%})")
    print(f"Registros marcados como sospechosos (notas de error/mal/revisar): {sospechosos}")
    print(f"Total de frames leidos: {total_frames}")
    print(f"LOGxx.txt presentes en data_extracted pero sin registro en el xlsx: {huerfanos}")

    faltantes = indice[~indice["disponible"]]
    if not faltantes.empty:
        print("\nRegistros sin archivo LOG asociado (primeros 10):")
        print(faltantes[["registro", "descripcion", "nombre_archivo"]].head(10).to_string(index=False))

    # Prueba de lectura de un frame concreto, para validar la forma de los datos.
    primero_disponible = indice[indice["disponible"]].iloc[0]
    frames = read_log_file(DATA_DIR / primero_disponible["archivo_log"])
    f0 = frames[0]
    print(
        f"\nEjemplo -> registro {primero_disponible['registro']} "
        f"({primero_disponible['descripcion']}): {len(frames)} frames, "
        f"grilla {f0.temperatures.shape}, temp media {f0.mean_temp:.1f} C "
        f"[{f0.min_temp:.1f}, {f0.max_temp:.1f}]"
    )


if __name__ == "__main__":
    main()
