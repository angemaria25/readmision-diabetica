"""Configuración central: rutas, semilla y constantes del dominio.

Todo número "mágico" del estudio vive aquí para que el experimento sea
reproducible y auditable desde un solo lugar.
"""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

# --- Rutas -----------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
OUTPUTS_DIR = ROOT / "outputs"

RAW_FILE = DATA_DIR / "diabetic_data.csv"
IDS_FILE = DATA_DIR / "IDS_mapping.csv"

# SHA-256 de los ficheros originales (UCI ML Repository, id 296).
# Si no coinciden, los resultados no son comparables con los reportados.
SHA256 = {
    "diabetic_data.csv": "0689e7ec031237dc63031b938805c48377748761a3b26acab621567afa24df97",
    "IDS_mapping.csv": "f1bb82b471cb34649352597572c9b1fb00bd27f77b9f5a22a03dc3eb1039749e",
}

# --- Reproducibilidad --------------------------------------------------------
SEED = 42
TEST_SIZE = 0.20  # fracción de PACIENTES reservada para test final
N_FOLDS = 5


def set_seed(seed: int = SEED) -> None:
    """Fija las semillas de todas las fuentes de azar usadas en el proyecto."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


# --- Dominio -----------------------------------------------------------------
TARGET_RAW = "readmitted"
TARGET = "readmit_30"  # 1 si reingresa en < 30 días
GROUP_COL = "patient_nbr"  # un paciente puede tener varios encuentros

# discharge_disposition_id que hacen imposible el reingreso
# (11 = fallecido, 19/20/21 = fallecido, 13/14 = hospicio).
DISCHARGE_EXCLUDE = {11, 13, 14, 19, 20, 21}

# Columnas que se eliminan por regla fija (no aprendida de los datos):
#  - weight: ~97 % faltante, no es recuperable
#  - examide, citoglipton: constantes en todo el dataset
# (encounter_id y patient_nbr se conservan para particiones y análisis de
#  sensibilidad, pero nunca entran como variables al modelo: ver split_xy).
DROP_COLS = ["weight", "examide", "citoglipton"]

# Faltantes "disfrazados": códigos de IDS_mapping.csv que significan
# NULL / Not Mapped / Not Available / Unknown. No aparecen como "?" pero
# no aportan información sobre el valor real.
HIDDEN_MISSING = {
    "admission_type_id": {5, 6, 8},
    "discharge_disposition_id": {18, 25, 26},
    "admission_source_id": {9, 15, 17, 20, 21},
}

# Conteos de cola larga (mediana 0, máximos de 21–76): se transforman con
# log1p dentro del pipeline para que los valores extremos legítimos no
# dominen a los modelos lineales.
SKEWED_COUNTS = ["number_outpatient", "number_emergency", "number_inpatient"]

MEDICATIONS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
    "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
    "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide",
    "insulin", "glyburide-metformin", "glipizide-metformin",
    "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone",
]

NUMERIC = [
    "age_num", "time_in_hospital", "num_lab_procedures", "num_procedures",
    "num_medications", "number_diagnoses", *SKEWED_COUNTS,
]

CATEGORICAL = [
    "race", "gender", "admission_type_id", "discharge_disposition_id",
    "admission_source_id", "payer_code", "medical_specialty",
    "diag_1_grp", "diag_2_grp", "diag_3_grp",
    "max_glu_serum", "A1Cresult", "change", "diabetesMed",
    *MEDICATIONS,
]
