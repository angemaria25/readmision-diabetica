"""CP5 — Evaluación única en el test reservado, límites y ciclo de vida.

1. Selección del modelo con una regla fijada ANTES de mirar el test:
   el de mayor recall@10 en la validación anidada; si un modelo más simple no
   se distingue de él (p de Holm > 0,05), se elige el más simple.
2. Métricas en test con IC 95 % por bootstrap agrupado por paciente.
3. Calibración (deciles de probabilidad predicha vs. tasa observada).
4. Rendimiento por subgrupos con el umbral global del top-10 %.
5. Sensibilidad: solo el primer encuentro de cada paciente.
6. Robustez ante cambios de registro (simulación de deriva) y PSI de la
   puntuación como señal de monitorización.
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from . import config, data, metrics, models, preprocessing, splits

OUT = config.OUTPUTS_DIR / "final"
MODELS_DIR = config.OUTPUTS_DIR / "modelos"
AJUSTE = config.OUTPUTS_DIR / "ajuste"
SIMPLICITY = ["arbol", "logreg", "rf", "hgb"]  # de más simple a más complejo
N_BOOT = 1000


# --- 1. Selección ------------------------------------------------------------------

def select_model() -> tuple[str, str]:
    nested = pd.read_csv(AJUSTE / "anidada_folds.csv")
    comps = pd.read_csv(AJUSTE / "comparaciones.csv")
    means = nested.groupby("modelo")["recall@10"].mean()
    best = means.idxmax()
    for name in SIMPLICITY[: SIMPLICITY.index(best)]:
        label = f"{best} ajustado - {name} ajustado"
        row = comps[comps.comparacion == label]
        if len(row) and row["p_holm"].iloc[0] > 0.05:
            return name, (f"'{name}' no se distingue de '{best}' (p Holm = "
                          f"{row['p_holm'].iloc[0]:.3f}) y es más simple")
    return best, f"'{best}' supera de forma significativa a todos los modelos más simples"


# --- utilidades --------------------------------------------------------------------

def _load():
    config.set_seed()
    df = preprocessing.clean(data.load_raw())
    return splits.train_test(df)


def _scores(est_map, X) -> dict[str, np.ndarray]:
    return {n: m.predict_proba(X)[:, 1] for n, m in est_map.items()}


def psi(ref: np.ndarray, new: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index con deciles de la distribución de referencia."""
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(ref, edges)[0] / len(ref)
    a = np.histogram(new, edges)[0] / len(new)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def bootstrap(y, scores: dict[str, np.ndarray], groups, refs: list[str]) -> pd.DataFrame:
    """IC 95 % por bootstrap de PACIENTES (respeta la dependencia intra-paciente).

    Las diferencias de recall@10 frente a cada modelo de ``refs`` son pareadas:
    se calculan sobre la misma remuestra.
    """
    rng = np.random.default_rng(config.SEED)
    idx_by_patient = pd.Series(np.arange(len(y))).groupby(groups).indices
    patients = np.array(list(idx_by_patient))
    lists = [idx_by_patient[p] for p in patients]
    names = list(scores)
    rec = {n: [] for n in names}
    auc = {n: [] for n in names}
    from sklearn.metrics import roc_auc_score
    for _ in range(N_BOOT):
        pick = rng.integers(0, len(patients), len(patients))
        idx = np.concatenate([lists[i] for i in pick])
        yb = y[idx]
        for n in names:
            rec[n].append(metrics.recall_at_k(yb, scores[n][idx], 0.10))
            auc[n].append(roc_auc_score(yb, scores[n][idx]))
    rows = []
    for n in names:
        r, a = np.array(rec[n]), np.array(auc[n])
        rows.append({"modelo": n,
                     "recall@10_ic_inf": np.percentile(r, 2.5), "recall@10_ic_sup": np.percentile(r, 97.5),
                     "roc_auc_ic_inf": np.percentile(a, 2.5), "roc_auc_ic_sup": np.percentile(a, 97.5)})
        for rname in refs:
            if n != rname:
                d = r - np.array(rec[rname])
                rows[-1].update({f"dif_vs_{rname}": d.mean(),
                                 f"dif_vs_{rname}_ic_inf": np.percentile(d, 2.5),
                                 f"dif_vs_{rname}_ic_sup": np.percentile(d, 97.5)})
    return pd.DataFrame(rows)


# --- análisis -----------------------------------------------------------------------

def calibration(y, p, n_bins: int = 10) -> pd.DataFrame:
    q = pd.qcut(p, n_bins, labels=False, duplicates="drop")
    t = pd.DataFrame({"decil": q, "p": p, "y": y}).groupby("decil").agg(
        n=("y", "size"), prob_media=("p", "mean"), tasa_observada=("y", "mean"))
    t["diferencia"] = t["tasa_observada"] - t["prob_media"]
    return t.reset_index()


def subgroups(test: pd.DataFrame, y, s) -> pd.DataFrame:
    thr = np.sort(s)[::-1][int(round(0.10 * len(s))) - 1]
    flagged = s >= thr
    age = pd.cut(test["age_num"], [0, 50, 70, 80, 100], right=False,
                 labels=["<50", "50-69", "70-79", ">=80"]).astype(str)
    defs = {
        "edad": age,
        "sexo": test["gender"],
        "raza": test["race"],
        "pagador_registrado": np.where(test["payer_code"] == "Missing", "no", "si"),
        "tipo_ingreso": test["admission_type_id"].replace(
            {"1": "Urgencia", "2": "Urgente", "3": "Programado"}).where(
            test["admission_type_id"].isin(["1", "2", "3"]), "Otro/Desconocido"),
    }
    from sklearn.metrics import roc_auc_score
    rows = []
    for var, g in defs.items():
        g = pd.Series(np.asarray(g), index=test.index)
        for level in sorted(g.unique()):
            m = (g == level).to_numpy()
            if m.sum() < 200:
                continue
            rows.append({
                "variable": var, "grupo": level, "n": int(m.sum()),
                "prevalencia": y[m].mean(),
                "pct_marcados": flagged[m].mean(),
                "recall_top10_global": flagged[m & (y == 1)].mean(),
                "precision_marcados": y[m & flagged].mean() if (m & flagged).any() else np.nan,
                "roc_auc": roc_auc_score(y[m], s[m]) if 0 < y[m].sum() < m.sum() else np.nan,
            })
    return pd.DataFrame(rows)


SCENARIOS = {
    "base": lambda X: X,
    "especialidad_no_registrada": lambda X: X.assign(medical_specialty="Missing"),
    "diagnosticos_sin_mapear (ICD-10)": lambda X: X.assign(
        diag_1_grp="Other", diag_2_grp="Other", diag_3_grp="Other"),
    "sin_historial_de_visitas": lambda X: X.assign(
        number_inpatient=0, number_emergency=0, number_outpatient=0),
}


def robustness(fitted, X_te, y_te, ref_scores: dict[str, np.ndarray]) -> pd.DataFrame:
    from sklearn.metrics import roc_auc_score
    rows = []
    for scen, fn in SCENARIOS.items():
        Xs = fn(X_te.copy())
        for n, m in fitted.items():
            s = m.predict_proba(Xs)[:, 1]
            rows.append({"escenario": scen, "modelo": n,
                         "recall@10": metrics.recall_at_k(y_te, s, 0.10),
                         "roc_auc": roc_auc_score(y_te, s) if np.ptp(s) > 0 else 0.5,
                         "psi_puntuacion_vs_train": psi(ref_scores[n], s) if n in ref_scores else np.nan})
    return pd.DataFrame(rows)


# --- orquestación --------------------------------------------------------------------

def run() -> str:
    OUT.mkdir(parents=True, exist_ok=True)
    chosen, reason = select_model()
    train, test = _load()
    X_tr, y_tr, _ = preprocessing.split_xy(train)
    X_te, y_te, g_te = preprocessing.split_xy(test)

    fitted = {n: models.get_models()[n][0].fit(X_tr, y_tr)
              for n in ("azar", "regla_ingresos_previos")}
    for n in SIMPLICITY:
        fitted[n] = joblib.load(MODELS_DIR / f"{n}.joblib")

    sc = _scores(fitted, X_te)
    pd.DataFrame({"y": y_te, "patient_nbr": g_te, **sc}).to_csv(OUT / "predicciones_test.csv", index=False)

    # 2. métricas + bootstrap
    point = pd.DataFrame([{"modelo": n, **metrics.all_metrics(y_te, s, n in SIMPLICITY)}
                          for n, s in sc.items()])
    boot = bootstrap(y_te, sc, g_te, refs=["regla_ingresos_previos", chosen])
    test_tab = point.merge(boot, on="modelo")
    test_tab.to_csv(OUT / "metricas_test.csv", index=False)

    # 3-6
    calib = pd.concat([calibration(y_te, sc[n]).assign(modelo=n) for n in SIMPLICITY])
    calib.to_csv(OUT / "calibracion.csv", index=False)
    sub = subgroups(test, y_te, sc[chosen])
    sub.to_csv(OUT / "subgrupos.csv", index=False)

    first = test.groupby(config.GROUP_COL)["encounter_id"].transform("min") == test["encounter_id"]
    first = first.to_numpy()
    sens = pd.DataFrame([{"modelo": n, "n": int(first.sum()),
                          **metrics.all_metrics(y_te[first], s[first], n in SIMPLICITY)}
                         for n, s in sc.items()])
    sens.to_csv(OUT / "sensibilidad_primer_encuentro.csv", index=False)

    train_scores = {n: fitted[n].predict_proba(X_tr)[:, 1] for n in SIMPLICITY}
    robust = robustness({n: fitted[n] for n in ["regla_ingresos_previos", *SIMPLICITY]},
                        X_te, y_te, train_scores)
    robust.to_csv(OUT / "robustez.csv", index=False)

    sel = {"modelo_elegido": chosen, "motivo": reason}
    (OUT / "seleccion.json").write_text(json.dumps(sel, indent=2, ensure_ascii=False), encoding="utf-8")

    def f3(df):
        return df.to_markdown(index=False, floatfmt=".3f")

    md = "\n".join([
        "# Evaluación final en test (una sola vez)", "",
        f"**Modelo elegido:** `{chosen}` — {reason}.", "",
        f"Test: {len(y_te):,} encuentros, {len(np.unique(g_te)):,} pacientes, prevalencia {y_te.mean():.3%}.", "",
        "## Métricas e IC 95 % (bootstrap de pacientes, B = 1000)", "", f3(test_tab), "",
        "## Calibración por deciles", "", f3(calib), "",
        f"## Subgrupos (`{chosen}`, umbral global del top-10 %)", "", f3(sub), "",
        "## Sensibilidad: solo el primer encuentro de cada paciente", "", f3(sens), "",
        "## Robustez ante cambios de registro (simulación de deriva)", "", f3(robust), "",
    ])
    (OUT / "resumen.md").write_text(md, encoding="utf-8")
    return md
