"""Limpieza y pipeline de preprocesamiento SIN fuga de información.

Se separan dos tipos de transformaciones:

1. ``clean``: reglas fijas, fila a fila o por columna, que NO aprenden nada de
   los datos (filtrar fallecidos, agrupar códigos ICD-9, mapear la edad...).
   Es seguro aplicarlas antes de partir en train/test.

2. ``build_preprocessor``: transformaciones que SÍ estiman parámetros
   (medias para escalar, categorías frecuentes, imputación). Van dentro de un
   ``sklearn.Pipeline`` para que se ajusten solo con el train de cada fold.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from . import config


# --- Reglas fijas --------------------------------------------------------------

def icd9_group(code) -> str:
    """Agrupa un código ICD-9 en las categorías de Strack et al. (2014)."""
    if pd.isna(code):
        return "Missing"
    code = str(code)
    if code.startswith(("V", "E")):
        return "Other"
    try:
        x = float(code)
    except ValueError:
        return "Other"
    if 250 <= x < 251:
        return "Diabetes"
    if 390 <= x <= 459 or int(x) == 785:
        return "Circulatory"
    if 460 <= x <= 519 or int(x) == 786:
        return "Respiratory"
    if 520 <= x <= 579 or int(x) == 787:
        return "Digestive"
    if 800 <= x <= 999:
        return "Injury"
    if 710 <= x <= 739:
        return "Musculoskeletal"
    if 580 <= x <= 629 or int(x) == 788:
        return "Genitourinary"
    if 140 <= x <= 239:
        return "Neoplasms"
    return "Other"


def age_to_num(bracket: str) -> float:
    """'[70-80)' -> 75.0 (punto medio del intervalo)."""
    lo, hi = bracket.strip("[)").split("-")
    return (int(lo) + int(hi)) / 2


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica solo reglas deterministas. Devuelve una copia."""
    df = df.copy()

    # Población: quien muere o va a hospicio no puede reingresar.
    df = df[~df["discharge_disposition_id"].isin(config.DISCHARGE_EXCLUDE)]
    # 3 registros con sexo inválido.
    df = df[df["gender"] != "Unknown/Invalid"]

    df[config.TARGET] = (df[config.TARGET_RAW] == "<30").astype(int)
    df["age_num"] = df["age"].map(age_to_num)
    for i in (1, 2, 3):
        df[f"diag_{i}_grp"] = df[f"diag_{i}"].map(icd9_group)

    # Los IDs administrativos son categorías, no cantidades. Los códigos que
    # significan NULL / Not Mapped / Not Available se unifican en una sola
    # categoría "Desconocido" (son faltantes disfrazados).
    for c, codes in config.HIDDEN_MISSING.items():
        df[c] = df[c].where(~df[c].isin(codes), -1).astype(str).replace("-1", "Desconocido")

    # Faltante en payer_code / medical_specialty / race: se trata como
    # categoría propia (la ausencia puede ser informativa; ver diagnóstico).
    for c in ("race", "payer_code", "medical_specialty"):
        df[c] = df[c].fillna("Missing")

    drop = config.DROP_COLS + ["age", "diag_1", "diag_2", "diag_3", config.TARGET_RAW]
    return df.drop(columns=drop).reset_index(drop=True)


def split_xy(df: pd.DataFrame):
    """Devuelve X, y y los grupos (paciente) para particiones agrupadas."""
    X = df[config.NUMERIC + config.CATEGORICAL]
    y = df[config.TARGET].to_numpy()
    groups = df[config.GROUP_COL].to_numpy()
    return X, y, groups


# --- Transformaciones aprendidas (van dentro del Pipeline) ---------------------

def build_preprocessor(min_frequency: float | int = 0.01) -> ColumnTransformer:
    """log1p en conteos de cola larga + escalado + one-hot con categorías raras agrupadas.

    ``min_frequency`` agrupa categorías poco frecuentes (p. ej. las ~70
    especialidades médicas) y se calcula SOLO con el train del fold. La media
    y desviación del escalado también se estiman solo con el train del fold.
    ``log1p`` no aprende parámetros, así que no puede filtrar información.
    """
    skewed = Pipeline([
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    other_numeric = [c for c in config.NUMERIC if c not in config.SKEWED_COUNTS]
    categorical = OneHotEncoder(
        handle_unknown="infrequent_if_exist",
        min_frequency=min_frequency,
        sparse_output=False,
    )
    return ColumnTransformer(
        [
            ("conteos", skewed, config.SKEWED_COUNTS),
            ("num", StandardScaler(), other_numeric),
            ("cat", categorical, config.CATEGORICAL),
        ],
        verbose_feature_names_out=False,
    )


def make_pipeline(model, **prep_kwargs) -> Pipeline:
    """Envuelve cualquier estimador con el preprocesamiento."""
    return Pipeline([("prep", build_preprocessor(**prep_kwargs)), ("model", model)])
