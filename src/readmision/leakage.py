"""Experimento de fuga: tres formas de construir la validación.

1. ``por_paciente``: el esquema usado en el estudio (StratifiedGroupKFold).
2. ``por_fila``: ignora que un paciente tiene varios encuentros.
3. ``sobremuestreo_antes``: duplica positivos hasta equilibrar clases ANTES de
   partir (práctica frecuente con este dataset). Copias idénticas de un mismo
   encuentro acaban en train y validación.

Solo usa el train (el test congelado no se toca). Mismo modelo, mismos
hiperparámetros y semillas: solo cambia cómo se forman los folds.

En el esquema 3 la validación tiene prevalencia ~50 %, así que recall@k y
PR-AUC no son comparables; la comparación válida es ROC-AUC, que no depende
de la prevalencia.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold

from . import config, data, metrics, models, preprocessing, splits

OUT = config.OUTPUTS_DIR / "fuga"
N_REPEATS = 2
MODEL = "hgb"


def run() -> str:
    config.set_seed()
    df = preprocessing.clean(data.load_raw())
    train, _ = splits.train_test(df)
    X, y, groups = preprocessing.split_xy(train)
    est, _ = models.get_models()[MODEL]

    # Esquema 3: sobremuestreo aleatorio de positivos sobre TODO el train.
    rng = np.random.default_rng(config.SEED)
    pos = np.flatnonzero(y == 1)
    extra = rng.choice(pos, size=(y == 0).sum() - len(pos), replace=True)
    idx_os = np.concatenate([np.arange(len(y)), extra])
    X_os, y_os, g_os = X.iloc[idx_os].reset_index(drop=True), y[idx_os], groups[idx_os]

    rows = []
    for r in range(N_REPEATS):
        seed = config.SEED + r
        skf = StratifiedKFold(config.N_FOLDS, shuffle=True, random_state=seed)
        schemes = {
            "1_por_paciente (sin fuga)": (X, y, groups, splits.cv_splitter(seed).split(X, y, groups)),
            "2_por_fila": (X, y, groups, skf.split(X, y)),
            "3_sobremuestreo_antes_de_partir": (X_os, y_os, g_os, skf.split(X_os, y_os)),
        }
        for name, (Xs, ys, gs, folds) in schemes.items():
            for f, (i_tr, i_va) in enumerate(folds):
                shared = len(set(gs[i_tr]) & set(gs[i_va]))
                m = clone(est).fit(Xs.iloc[i_tr], ys[i_tr])
                s = m.predict_proba(Xs.iloc[i_va])[:, 1]
                rows.append({"esquema": name, "repeticion": r, "fold": f,
                             "pacientes_compartidos": shared,
                             "prevalencia_val": ys[i_va].mean(),
                             **metrics.all_metrics(ys[i_va], s)})

    res = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / "fuga_folds.csv", index=False)
    cols = ["pacientes_compartidos", "prevalencia_val", "recall@10", "pr_auc", "roc_auc"]
    summ = res.groupby("esquema")[cols].agg(["mean", "std"]).round(4)
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    md = "\n".join([
        f"# Experimento de fuga ({MODEL}, {N_REPEATS}×{config.N_FOLDS} folds, solo train)",
        "",
        "En el esquema 3 la prevalencia de validación es ~50 %: solo ROC-AUC es comparable.",
        "", summ.to_markdown(), "",
    ])
    (OUT / "resumen.md").write_text(md, encoding="utf-8")
    return md
