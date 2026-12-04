"""CP5 — Ajuste de hiperparámetros dentro de la validación (validación anidada).

- **Bucle externo**: los mismos 5 folds agrupados por paciente de la repetición 0
  de la CP4 (misma semilla). Estima cuánto rinde el *procedimiento* "buscar
  hiperparámetros + entrenar", no una configuración elegida a posteriori.
- **Bucle interno**: búsqueda aleatoria con 3 folds agrupados por paciente,
  usando solo el train del fold externo. El fold externo nunca participa en la
  elección de hiperparámetros.
- **Presupuesto fijo e igual para todos los modelos**: ``N_ITER`` combinaciones
  por búsqueda. Así ningún modelo gana por haber explorado más.
- Criterio de selección interno: recall@10 (la métrica principal).

Como el bucle externo coincide con la repetición 0 de la CP4, la diferencia
"ajustado − por defecto" es pareada fold a fold.

Al final, la misma búsqueda se repite sobre todo el train para obtener el
modelo definitivo de cada familia, que se evalúa una sola vez en el test.
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.base import clone
from sklearn.metrics import make_scorer
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold

from . import config, data, metrics, models, preprocessing, splits
from .evaluation import corrected_ttest, holm

OUT = config.OUTPUTS_DIR / "ajuste"
MODELS_DIR = config.OUTPUTS_DIR / "modelos"
N_ITER = 10
INNER_FOLDS = 3
CANDIDATES = ["arbol", "logreg", "rf", "hgb"]

# Espacios de búsqueda. "prep__cat__min_frequency" ajusta también el umbral para
# agrupar categorías raras: forma parte del modelo y se elige dentro de la CV.
SPACES = {
    "arbol": {
        "model__max_depth": [3, 4, 5, 6, 8, 10, 12],
        "model__min_samples_leaf": [20, 50, 100, 200, 500],
        "model__criterion": ["gini", "entropy"],
    },
    "logreg": {
        "model__C": loguniform(1e-3, 10),
        "prep__cat__min_frequency": [0.002, 0.005, 0.01, 0.02],
    },
    "rf": {
        "model__min_samples_leaf": [5, 10, 20, 50, 100],
        "model__max_features": ["sqrt", 0.1, 0.2, 0.3],
        "model__max_depth": [None, 10, 16, 24],
        "model__n_estimators": [200, 300],
    },
    "hgb": {
        "model__learning_rate": loguniform(0.01, 0.2),
        "model__max_iter": [100, 200, 300, 500],
        "model__max_leaf_nodes": [7, 15, 31, 63],
        "model__min_samples_leaf": [20, 50, 100, 200],
        "model__l2_regularization": [0.0, 0.5, 1.0, 5.0],
    },
}

SCORER = make_scorer(metrics.recall_at_k, response_method="predict_proba")


def make_search(name: str, seed: int) -> RandomizedSearchCV:
    est, _ = models.get_models(seed)[name]
    est = clone(est)
    if name == "rf":
        # El paralelismo va en la búsqueda; evita sobresuscribir los núcleos.
        est.set_params(model__n_jobs=1)
    return RandomizedSearchCV(
        est, SPACES[name], n_iter=N_ITER, scoring=SCORER,
        cv=StratifiedGroupKFold(INNER_FOLDS, shuffle=True, random_state=seed),
        refit=True, random_state=seed, n_jobs=-1,
    )


def _load_train():
    config.set_seed()
    df = preprocessing.clean(data.load_raw())
    train, _ = splits.train_test(df)
    return preprocessing.split_xy(train)


def nested_cv() -> pd.DataFrame:
    X, y, groups = _load_train()
    outer = splits.cv_splitter(seed=config.SEED)  # = repetición 0 de la CP4
    rows = []
    for f, (i_tr, i_va) in enumerate(outer.split(X, y, groups)):
        for name in CANDIDATES:
            search = make_search(name, config.SEED + f)
            search.fit(X.iloc[i_tr], y[i_tr], groups=groups[i_tr])
            s = search.predict_proba(X.iloc[i_va])[:, 1]
            params = {k.split("__", 1)[1]: (float(v) if isinstance(v, np.floating) else v)
                      for k, v in search.best_params_.items()}
            rows.append({"fold": f, "modelo": name,
                         "recall@10_interno": search.best_score_,
                         "mejores_parametros": json.dumps(params, default=str),
                         **metrics.all_metrics(y[i_va], s)})
            print(f"fold {f} {name}: recall@10 externo = {rows[-1]['recall@10']:.4f}")
    return pd.DataFrame(rows)


def compare(nested: pd.DataFrame) -> pd.DataFrame:
    """Ajustado vs. por defecto (pareado) y comparaciones entre modelos ajustados."""
    cv = pd.read_csv(config.OUTPUTS_DIR / "cv" / "resultados_folds.csv")
    default = cv[cv.repeticion == 0]
    n_tr, n_va = int(default["n_train"].mean()), int(default["n_val"].mean())
    rows = []

    def add(label, a, b, metric="recall@10"):
        d = a - b
        mean, lo, hi, p = corrected_ttest(d, n_tr, n_va)
        rows.append({"comparacion": label, "metrica": metric, "dif_media": mean,
                     "ic95_inf": lo, "ic95_sup": hi, "p_corregido": p,
                     "folds_a_favor": int((d > 0).sum()), "folds_total": len(d)})

    for name in CANDIDATES:
        a = nested[nested.modelo == name].sort_values("fold")["recall@10"].to_numpy()
        b = default[default.modelo == name].sort_values("fold")["recall@10"].to_numpy()
        add(f"{name} ajustado - {name} por defecto", a, b)
    base = default[default.modelo == "regla_ingresos_previos"].sort_values("fold")["recall@10"].to_numpy()
    for name in CANDIDATES:
        a = nested[nested.modelo == name].sort_values("fold")["recall@10"].to_numpy()
        add(f"{name} ajustado - regla_ingresos_previos", a, base)
    for i, b_name in enumerate(CANDIDATES):
        for a_name in CANDIDATES[i + 1:]:
            a = nested[nested.modelo == a_name].sort_values("fold")["recall@10"].to_numpy()
            b = nested[nested.modelo == b_name].sort_values("fold")["recall@10"].to_numpy()
            add(f"{a_name} ajustado - {b_name} ajustado", a, b)
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p_corregido"].to_numpy())
    return out


def fit_final() -> dict:
    """Repite la búsqueda sobre todo el train y guarda el modelo final de cada familia."""
    X, y, groups = _load_train()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    best = {}
    for name in CANDIDATES:
        search = make_search(name, config.SEED)
        search.fit(X, y, groups=groups)
        joblib.dump(search.best_estimator_, MODELS_DIR / f"{name}.joblib")
        best[name] = {
            "recall@10_cv_interna": round(float(search.best_score_), 4),
            "parametros": {k.split("__", 1)[1]: (float(v) if isinstance(v, np.floating) else v)
                           for k, v in search.best_params_.items()},
        }
        print(f"final {name}: {best[name]}")
    return best


def run() -> str:
    OUT.mkdir(parents=True, exist_ok=True)
    nested = nested_cv()
    nested.to_csv(OUT / "anidada_folds.csv", index=False)
    comps = compare(nested)
    comps.to_csv(OUT / "comparaciones.csv", index=False)
    best = fit_final()
    (OUT / "parametros_finales.json").write_text(
        json.dumps(best, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    summ = nested.groupby("modelo")[["recall@10", "recall@5", "recall@20", "pr_auc",
                                     "roc_auc", "brier", "recall@10_interno"]].agg(["mean", "std"])
    summ = summ.loc[CANDIDATES]
    table = pd.DataFrame({m: [f"{summ.loc[i, (m, 'mean')]:.3f} ± {summ.loc[i, (m, 'std')]:.3f}"
                              for i in summ.index]
                          for m in ["recall@10", "recall@10_interno", "pr_auc", "roc_auc", "brier"]},
                         index=summ.index)
    c = comps.copy()
    for col in ("dif_media", "ic95_inf", "ic95_sup"):
        c[col] = c[col].map(lambda v: f"{v:+.4f}")
    for col in ("p_corregido", "p_holm"):
        c[col] = c[col].map(lambda v: f"{v:.3g}")
    md = "\n".join([
        f"# Validación anidada (5 folds externos × {INNER_FOLDS} internos, {N_ITER} combinaciones por búsqueda)",
        "", table.to_markdown(), "",
        "recall@10_interno = mejor puntuación de la búsqueda interna (optimista por selección).", "",
        "## Comparaciones (t-test corregido, p ajustado por Holm)", "",
        c.to_markdown(index=False), "",
        "## Hiperparámetros finales (búsqueda sobre todo el train)", "",
        "```json", json.dumps(best, indent=2, ensure_ascii=False, default=str), "```", "",
    ])
    (OUT / "resumen.md").write_text(md, encoding="utf-8")
    return md
