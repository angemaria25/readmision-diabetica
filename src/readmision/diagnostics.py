"""Diagnóstico de calidad de datos (CP3).

Genera tablas en ``outputs/diagnostico/`` y un resumen en Markdown. Este
módulo describe; las decisiones y su justificación están en
``docs/cp3_preparacion_datos.md``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from . import config

OUT = config.OUTPUTS_DIR / "diagnostico"


def _is_text(s: pd.Series) -> bool:
    # pandas >= 3 usa dtype "str" en lugar de object para texto
    return pd.api.types.is_string_dtype(s) or s.dtype == object


def _target(raw: pd.DataFrame) -> pd.Series:
    return (raw[config.TARGET_RAW] == "<30").astype(int)


def missing_indicators(raw: pd.DataFrame) -> dict[str, pd.Series]:
    """Indicadores booleanos de ausencia, incluidos los faltantes disfrazados."""
    ind = {c: raw[c].isna() for c in ("weight", "payer_code", "medical_specialty", "race")}
    ind["A1Cresult (no medido)"] = raw["A1Cresult"] == "None"
    ind["max_glu_serum (no medido)"] = raw["max_glu_serum"] == "None"
    for c, codes in config.HIDDEN_MISSING.items():
        ind[f"{c} (desconocido)"] = raw[c].isin(codes)
    return ind


# --- 1. Calidad general ---------------------------------------------------------

def missing_table(raw: pd.DataFrame) -> pd.DataFrame:
    """Faltantes explícitos ('?'), 'no medido' ('None') y disfrazados (códigos)."""
    rows = []
    for c in raw.columns:
        n_q = int(raw[c].isna().sum())
        n_none = int((raw[c] == "None").sum()) if _is_text(raw[c]) else 0
        n_hidden = int(raw[c].isin(config.HIDDEN_MISSING.get(c, set())).sum())
        if n_q or n_none or n_hidden:
            rows.append({
                "columna": c,
                "faltante_?": n_q,
                "pct_faltante": round(100 * n_q / len(raw), 2),
                "no_medido_None": n_none,
                "pct_no_medido": round(100 * n_none / len(raw), 2),
                "codigo_desconocido": n_hidden,
                "pct_desconocido": round(100 * n_hidden / len(raw), 2),
            })
    return pd.DataFrame(rows).sort_values(
        ["pct_faltante", "pct_no_medido", "pct_desconocido"], ascending=False)


def noise_checks(raw: pd.DataFrame) -> pd.DataFrame:
    """Valores imposibles, inconsistentes o sospechosos."""
    checks = []

    def add(desc, n):
        checks.append({"comprobacion": desc, "n_filas": int(n),
                       "pct": round(100 * n / len(raw), 3)})

    add("Filas duplicadas exactas", raw.duplicated().sum())
    add("encounter_id repetido", raw["encounter_id"].duplicated().sum())
    add("gender = Unknown/Invalid", (raw["gender"] == "Unknown/Invalid").sum())
    add("Alta por fallecimiento/hospicio (no puede reingresar)",
        raw["discharge_disposition_id"].isin(config.DISCHARGE_EXCLUDE).sum())
    add("Fallecido/hospicio con readmitted != NO (inconsistente)",
        (raw["discharge_disposition_id"].isin(config.DISCHARGE_EXCLUDE)
         & (raw[config.TARGET_RAW] != "NO")).sum())
    for i in (1, 2, 3):
        code = raw[f"diag_{i}"].dropna().astype(str)
        numeric_ok = pd.to_numeric(code, errors="coerce").notna()
        ve = code.str.match(r"^[VE]\d")
        add(f"diag_{i}: código no numérico ni V/E (inválido)", (~numeric_ok & ~ve).sum())
    add("time_in_hospital fuera de [1, 14]",
        (~raw["time_in_hospital"].between(1, 14)).sum())
    add("num_medications = 0 con diabetesMed = Yes",
        ((raw["num_medications"] == 0) & (raw["diabetesMed"] == "Yes")).sum())
    add("change = Ch sin ningún fármaco Up/Down",
        ((raw["change"] == "Ch")
         & ~raw[config.MEDICATIONS].isin(["Up", "Down"]).any(axis=1)).sum())
    return pd.DataFrame(checks)


# --- 2. Mecanismo de los faltantes ----------------------------------------------

def cramers_v(a: pd.Series, b: pd.Series) -> tuple[float, float]:
    """V de Cramér (tamaño del efecto) y p-valor del chi-cuadrado."""
    table = pd.crosstab(a, b)
    if table.shape[0] < 2 or table.shape[1] < 2:
        return np.nan, np.nan
    chi2, p, _, _ = chi2_contingency(table, correction=False)
    n = table.to_numpy().sum()
    k = min(table.shape) - 1
    return float(np.sqrt(chi2 / (n * k))), float(p)


def missing_vs_target(raw: pd.DataFrame) -> pd.DataFrame:
    """Tasa de reingreso <30 según la variable falte o no."""
    y = _target(raw)
    rows = []
    for name, miss in missing_indicators(raw).items():
        v, p = cramers_v(miss, y)
        rows.append({
            "variable": name,
            "pct_ausente": round(100 * miss.mean(), 2),
            "tasa_<30_si_ausente": round(100 * y[miss].mean(), 2) if miss.any() else np.nan,
            "tasa_<30_si_presente": round(100 * y[~miss].mean(), 2),
            "V_cramer": round(v, 4),
            "p_valor": p,
        })
    return pd.DataFrame(rows)


def missing_vs_covariates(raw: pd.DataFrame) -> pd.DataFrame:
    """V de Cramér entre cada indicador de ausencia y variables observadas.

    Si la ausencia depende de variables observadas, se descarta MCAR y el
    mecanismo es al menos MAR. Con ~100 000 filas casi todo p-valor sale
    significativo, por eso se reporta el tamaño del efecto (V).
    """
    covs = {
        "edad": raw["age"],
        "tipo_ingreso": raw["admission_type_id"],
        "origen_ingreso": raw["admission_source_id"],
        "destino_alta": raw["discharge_disposition_id"],
        "pagador_falta": raw["payer_code"].isna(),
        "ingresos_previos>0": raw["number_inpatient"] > 0,
    }
    rows = []
    for name, miss in missing_indicators(raw).items():
        row = {"variable": name}
        for cname, cov in covs.items():
            v, _ = cramers_v(miss, cov)
            row[cname] = round(v, 3)
        rows.append(row)
    return pd.DataFrame(rows)


# --- 3. Atípicos -----------------------------------------------------------------

def outliers_iqr(raw: pd.DataFrame) -> pd.DataFrame:
    """Atípicos por 1.5·IQR y si se asocian al objetivo (¿error o señal?)."""
    y = _target(raw)
    cols = [c for c in config.NUMERIC if c in raw.columns]
    rows = []
    for c in cols:
        s = raw[c]
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        hi = q3 + 1.5 * iqr
        out = (s < q1 - 1.5 * iqr) | (s > hi)
        rows.append({
            "columna": c, "min": s.min(), "q1": q1, "mediana": s.median(),
            "q3": q3, "p99": s.quantile(0.99), "max": s.max(),
            "pct_atipicos_IQR": round(100 * out.mean(), 2),
            "asimetria": round(float(s.skew()), 2),
            "tasa_<30_atipicos": round(100 * y[out].mean(), 2) if out.any() else np.nan,
            "tasa_<30_resto": round(100 * y[~out].mean(), 2),
        })
    return pd.DataFrame(rows)


# --- Informe ----------------------------------------------------------------------

def run(raw: pd.DataFrame, clean_df: pd.DataFrame) -> str:
    OUT.mkdir(parents=True, exist_ok=True)
    miss = missing_table(raw)
    noise = noise_checks(raw)
    miss_y = missing_vs_target(raw)
    miss_x = missing_vs_covariates(raw)
    outl = outliers_iqr(raw)
    target = raw[config.TARGET_RAW].value_counts().rename("n").to_frame()
    target["pct"] = (100 * target["n"] / len(raw)).round(2)
    constant = [c for c in raw.columns if raw[c].nunique(dropna=False) == 1]
    card = raw.select_dtypes(exclude="number").nunique().sort_values(ascending=False)
    enc_per_patient = raw.groupby(config.GROUP_COL).size()

    miss.to_csv(OUT / "faltantes.csv", index=False)
    noise.to_csv(OUT / "ruido.csv", index=False)
    miss_y.to_csv(OUT / "faltantes_vs_objetivo.csv", index=False)
    miss_x.to_csv(OUT / "faltantes_vs_covariables.csv", index=False)
    outl.to_csv(OUT / "atipicos_iqr.csv", index=False)
    target.to_csv(OUT / "distribucion_objetivo.csv")
    card.rename("n_categorias").to_csv(OUT / "cardinalidad.csv")

    miss_y_fmt = miss_y.assign(p_valor=miss_y["p_valor"].map(lambda v: f"{v:.2g}"))
    md = [
        "# Diagnóstico de datos — Diabetes 130-US hospitals (1999–2008)",
        "",
        f"- Encuentros (filas): **{len(raw):,}**, columnas: **{raw.shape[1]}**",
        f"- Pacientes únicos: **{raw[config.GROUP_COL].nunique():,}**; "
        f"pacientes con >1 encuentro: **{(enc_per_patient > 1).sum():,}** "
        f"({100 * (enc_per_patient > 1).mean():.1f} %); máximo: {enc_per_patient.max()} encuentros",
        f"- Columnas constantes: {', '.join(constant) or 'ninguna'}",
        f"- Tras limpieza: **{len(clean_df):,}** filas, "
        f"prevalencia <30 = **{100 * clean_df[config.TARGET].mean():.2f} %**",
        "",
        "## Variable objetivo (cruda)", "", target.to_markdown(), "",
        "## Faltantes: explícitos ('?'), no medidos ('None') y disfrazados (códigos)", "",
        miss.to_markdown(index=False), "",
        "## Ausencia vs. objetivo", "", miss_y_fmt.to_markdown(index=False), "",
        "## Ausencia vs. variables observadas (V de Cramér)", "",
        miss_x.to_markdown(index=False), "",
        "## Ruido e inconsistencias", "", noise.to_markdown(index=False), "",
        "## Atípicos (regla 1.5·IQR)", "", outl.to_markdown(index=False), "",
        "## Cardinalidad de variables categóricas", "",
        card.rename("n_categorias").to_frame().to_markdown(), "",
    ]
    text = "\n".join(md)
    (OUT / "resumen.md").write_text(text, encoding="utf-8")
    return text
