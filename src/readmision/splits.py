"""Particiones agrupadas por paciente.

Un mismo paciente aparece en varios encuentros (~30 % de las filas). Si sus
encuentros caen a la vez en train y test, el modelo "reconoce" al paciente y
la métrica de test sale optimista: es fuga de información. Por eso todas las
particiones se hacen por ``patient_nbr``.

El conjunto de test se congela una sola vez (``outputs/splits/test_patients.csv``)
y no se toca hasta la evaluación final.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

from . import config

SPLIT_DIR = config.OUTPUTS_DIR / "splits"
TEST_PATIENTS = SPLIT_DIR / "test_patients.csv"


def make_test_split(df: pd.DataFrame, seed: int = config.SEED) -> np.ndarray:
    """Elige los pacientes de test y los guarda en disco. Devuelve sus IDs."""
    gss = GroupShuffleSplit(n_splits=1, test_size=config.TEST_SIZE, random_state=seed)
    _, test_idx = next(gss.split(df, groups=df[config.GROUP_COL]))
    patients = np.sort(df.iloc[test_idx][config.GROUP_COL].unique())
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    pd.Series(patients, name=config.GROUP_COL).to_csv(TEST_PATIENTS, index=False)
    return patients


def train_test(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separa usando la lista congelada de pacientes de test."""
    if not TEST_PATIENTS.exists():
        raise FileNotFoundError("Ejecuta primero: python -m readmision.cli prepare")
    test_ids = set(pd.read_csv(TEST_PATIENTS)[config.GROUP_COL])
    mask = df[config.GROUP_COL].isin(test_ids)
    return df[~mask].reset_index(drop=True), df[mask].reset_index(drop=True)


def cv_splitter(seed: int = config.SEED) -> StratifiedGroupKFold:
    """Validación cruzada sobre train: estratificada por clase y agrupada por paciente."""
    return StratifiedGroupKFold(n_splits=config.N_FOLDS, shuffle=True, random_state=seed)
