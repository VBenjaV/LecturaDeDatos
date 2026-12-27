"""Lectura de DescripcionPosiciones.xlsx: la tabla que describe cada escena registrada
(quien, en que posicion/postura) y la vincula con su archivo LOGxx.txt."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

# Las filas 0 y 1 de la hoja estan vacias y la fila 2 trae los encabezados;
# los datos empiezan en la fila 3 (todo 0-indexado, ver exploracion previa del archivo).
_HEADER_ROW = 2
_DATA_START_ROW = 3

_COL_REGISTRO = 0
_COL_DESCRIPCION_1 = 1
_COL_ARCHIVO_1 = 2
_COL_DESCRIPCION_2 = 4
_COL_ARCHIVO_LOG = 5  # texto tipo "lock 12" / "log 30" -> numero de LOGxx.txt
_COL_NOTAS_1 = 6
_COL_NOTAS_2 = 10

_LOG_NUM_RE = re.compile(r"(\d+)")
_SOSPECHOSO_KEYWORDS = ("mal", "error", "elimina", "revisar")


def _extraer_log_number(valor) -> int | None:
    if not isinstance(valor, str):
        return None
    match = _LOG_NUM_RE.search(valor)
    return int(match.group(1)) if match else None


def _es_sospechoso(*notas: str) -> bool:
    texto = " ".join(n for n in notas if isinstance(n, str)).lower()
    return any(kw in texto for kw in _SOSPECHOSO_KEYWORDS)


def load_positions(xlsx_path: str | Path) -> pd.DataFrame:
    """Devuelve una tabla limpia con una fila por registro de la hoja de posiciones.

    Columnas: registro, descripcion, nombre_archivo, log_number, notas, sospechoso.
    `log_number` queda en None cuando la fila no tiene un LOGxx.txt asociado
    (p.ej. los registros de "Mascota" al final de la hoja, sin captura entregada).
    """
    raw = pd.read_excel(xlsx_path, sheet_name=0, header=None)
    data = raw.iloc[_DATA_START_ROW:].reset_index(drop=True)

    descripcion = data[_COL_DESCRIPCION_2].where(data[_COL_DESCRIPCION_2].notna(), data[_COL_DESCRIPCION_1])
    notas = [
        _es_sospechoso(n1, n2)
        for n1, n2 in zip(data[_COL_NOTAS_1], data[_COL_NOTAS_2])
    ]

    out = pd.DataFrame(
        {
            "registro": data[_COL_REGISTRO],
            "descripcion": descripcion,
            "nombre_archivo": data[_COL_ARCHIVO_1],
            "log_number": data[_COL_ARCHIVO_LOG].map(_extraer_log_number),
            "notas": data[[_COL_NOTAS_1, _COL_NOTAS_2]].apply(
                lambda row: " | ".join(str(v) for v in row if isinstance(v, str)), axis=1
            ),
            "sospechoso": notas,
        }
    )

    out = out[out["registro"].notna()].reset_index(drop=True)
    out["registro"] = out["registro"].astype(int)
    return out
