"""Carga del dataset crudo con el tratamiento correcto de los faltantes.

Detalle importante: en este CSV los faltantes se codifican como "?", mientras
que "None" en max_glu_serum / A1Cresult significa "prueba no realizada", que
es información, no un faltante. pandas, por defecto, convierte "None" en NaN,
así que hay que desactivar los valores NA por defecto.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from . import config


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_files() -> None:
    """Falla si los datos no son exactamente los originales."""
    for name, expected in config.SHA256.items():
        path = config.DATA_DIR / name
        if not path.exists():
            raise FileNotFoundError(
                f"Falta {path}. Ver data/README.md para obtener los datos."
            )
        got = sha256(path)
        if got != expected:
            raise ValueError(f"{name}: SHA-256 {got} no coincide con {expected}")


def load_raw(verify: bool = True) -> pd.DataFrame:
    """Lee diabetic_data.csv tal cual, con '?' como único marcador de faltante."""
    if verify:
        verify_files()
    return pd.read_csv(
        config.RAW_FILE,
        na_values=["?"],
        keep_default_na=False,  # "None" NO es faltante aquí
        low_memory=False,
    )


def load_id_mappings() -> dict[str, pd.DataFrame]:
    """IDS_mapping.csv contiene tres tablas apiladas separadas por líneas vacías."""
    tables: dict[str, pd.DataFrame] = {}
    lines = config.IDS_FILE.read_text(encoding="utf-8").splitlines()
    block: list[str] = []
    for line in [*lines, ","]:
        if line.strip(", ") == "":
            if block:
                key = block[0].split(",")[0]
                rows = [r.split(",", 1) for r in block[1:]]
                tables[key] = pd.DataFrame(
                    [(int(a), b.strip().strip('"')) for a, b in rows],
                    columns=["id", "description"],
                )
                block = []
        else:
            block.append(line)
    return tables
