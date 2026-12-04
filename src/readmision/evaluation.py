"""Protocolo de evaluación (CP4).

- Solo se usa el TRAIN (el test congelado no se toca hasta la evaluación final).
- Validación cruzada 5 folds, estratificada y agrupada por paciente, repetida
  ``N_REPEATS`` veces con semillas distintas -> 15 estimaciones por modelo.
- Todos los modelos ven exactamente los mismos folds, así que las diferencias
  son PAREADAS (fold a fold).
- Para comparar dos modelos se usa el t-test de remuestreo corregido de
  Nadeau y Bengio (2003): los folds comparten datos de entrenamiento, así que
  las 15 estimaciones no son independientes y el t-test ingenuo daría
  intervalos demasiado estrechos.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone

from . import config, data, metrics, models, preprocessing, splits

OUT = config.OUTPUTS_DIR / "cv"
N_REPEATS = 3
PRIMARY = "recall@10"
BASELINE = "regla_ingresos_previos"
CANDIDATES = ["arbol", "logreg", "rf", "hgb"]


def comparisons() -> list[tuple[str, str]]:
    """Cada candidato contra el baseline + todos los pares de candidatos."""
    pairs = [(m, BASELINE) for m in CANDIDATES]
    pairs += [(a, b) for i, b in enumerate(CANDIDATES) for a in CANDIDATES[i + 1:]]
    return pairs


def holm(pvalues: np.ndarray) -> np.ndarray:
    """Corrección de Holm–Bonferroni para comparaciones múltiples."""
    p = np.asarray(pvalues)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def run_cv(n_repeats: int = N_REPEATS) -> pd.DataFrame:
    config.set_seed()
    df = preprocessing.clean(data.load_raw())
    train, _ = splits.train_test(df)
    X, y, groups = preprocessing.split_xy(train)

    rows = []
    for r in range(n_repeats):
        cv = splits.cv_splitter(seed=config.SEED + r)
        for f, (i_tr, i_va) in enumerate(cv.split(X, y, groups)):
            for name, (est, is_proba) in models.get_models().items():
                t0 = time.perf_counter()
                m = clone(est).fit(X.iloc[i_tr], y[i_tr])
                scores = m.predict_proba(X.iloc[i_va])[:, 1]
                res = metrics.all_metrics(y[i_va], scores, is_proba)
                rows.append({"repeticion": r, "fold": f, "modelo": name,
                             "n_train": len(i_tr), "n_val": len(i_va),
                             "segundos": round(time.perf_counter() - t0, 2), **res})
            print(f"repetición {r} fold {f} listo")
    return pd.DataFrame(rows)


def corrected_ttest(diff: np.ndarray, n_train: int, n_test: int, alpha: float = 0.05):
    """Nadeau & Bengio (2003). Devuelve media, IC al 95 % y p-valor bilateral."""
    J = len(diff)
    mean = diff.mean()
    var = diff.var(ddof=1) * (1 / J + n_test / n_train)
    se = np.sqrt(var)
    t = mean / se if se > 0 else np.inf
    p = 2 * stats.t.sf(abs(t), df=J - 1)
    h = stats.t.ppf(1 - alpha / 2, df=J - 1) * se
    return mean, mean - h, mean + h, p


def summarize(res: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    metric_cols = ["recall@10", "recall@5", "recall@20", "precision@10",
                   "pr_auc", "roc_auc", "brier", "segundos"]
    summary = res.groupby("modelo")[metric_cols].agg(["mean", "std"])
    order = list(models.get_models())
    summary = summary.loc[order]

    comps = []
    n_tr, n_va = int(res["n_train"].mean()), int(res["n_val"].mean())
    for a, b in comparisons():
        for metric in ("recall@10", "pr_auc", "roc_auc"):
            ra = res[res.modelo == a].sort_values(["repeticion", "fold"])[metric].to_numpy()
            rb = res[res.modelo == b].sort_values(["repeticion", "fold"])[metric].to_numpy()
            d = ra - rb
            mean, lo, hi, p = corrected_ttest(d, n_tr, n_va)
            comps.append({"comparacion": f"{a} - {b}", "metrica": metric,
                          "dif_media": mean, "ic95_inf": lo, "ic95_sup": hi,
                          "p_corregido": p, "folds_a_favor": int((d > 0).sum()),
                          "folds_total": len(d)})
    comps = pd.DataFrame(comps)
    # Holm dentro de cada métrica: se hacen varias comparaciones a la vez y,
    # sin corregir, alguna saldría "significativa" por azar.
    comps["p_holm"] = comps.groupby("metrica")["p_corregido"].transform(
        lambda s: pd.Series(holm(s.to_numpy()), index=s.index))
    return summary, comps


def write_report(res: pd.DataFrame, summary: pd.DataFrame, comps: pd.DataFrame) -> str:
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / "resultados_folds.csv", index=False)
    flat = summary.copy()
    flat.columns = [f"{m}_{s}" for m, s in flat.columns]
    flat.to_csv(OUT / "resumen_modelos.csv")
    comps.to_csv(OUT / "comparaciones.csv", index=False)

    def fmt(m, s):
        return "—" if pd.isna(m) else f"{m:.3f} ± {s:.3f}"

    table = pd.DataFrame({
        metric: [fmt(summary.loc[i, (metric, "mean")], summary.loc[i, (metric, "std")])
                 for i in summary.index]
        for metric in ["recall@10", "recall@5", "recall@20", "pr_auc", "roc_auc", "brier"]
    }, index=summary.index)
    c = comps.copy()
    for col in ("dif_media", "ic95_inf", "ic95_sup"):
        c[col] = c[col].map(lambda v: f"{v:+.4f}")
    for col in ("p_corregido", "p_holm"):
        c[col] = c[col].map(lambda v: f"{v:.3g}")

    reps = res["repeticion"].nunique()
    folds = res["fold"].nunique()
    md = "\n".join([
        "# Resultados de validación cruzada (solo train)",
        "",
        f"{reps} repeticiones × {folds} folds agrupados por paciente = {reps * folds} "
        "estimaciones por modelo. Media ± desviación estándar entre folds.",
        "",
        table.to_markdown(), "",
        "## Comparaciones pareadas (t-test corregido de Nadeau–Bengio, p ajustado por Holm)", "",
        c.sort_values(["metrica", "comparacion"]).to_markdown(index=False), "",
    ])
    (OUT / "resumen.md").write_text(md, encoding="utf-8")
    return md


def main(n_repeats: int = N_REPEATS) -> str:
    res = run_cv(n_repeats)
    summary, comps = summarize(res)
    return write_report(res, summary, comps)
