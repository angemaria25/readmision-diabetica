"""Punto de entrada: ``python -m readmision.cli <comando>``.

Comandos
--------
diagnose  Diagnóstico de calidad -> outputs/diagnostico/
prepare   Limpia, congela la partición de test por paciente y comprueba
          que el pipeline se ajusta sin fuga (solo con train).
fuga      Experimento: partición por fila vs. por paciente -> outputs/fuga/
cv        Validación cruzada repetida de baselines y modelos -> outputs/cv/
tune      Ajuste de hiperparámetros con validación anidada -> outputs/ajuste/
final     Evaluación única en test, calibración, subgrupos, robustez -> outputs/final/
figures   Figuras del informe -> docs/figuras/
all       Todo lo anterior, en orden.
"""

from __future__ import annotations

import argparse
import json
import platform

import sklearn

from . import config, data, diagnostics, evaluation, final, figures, leakage, preprocessing, splits, tuning


def cmd_diagnose() -> None:
    raw = data.load_raw()
    clean_df = preprocessing.clean(raw)
    diagnostics.run(raw, clean_df)
    print(f"Diagnóstico escrito en {diagnostics.OUT}")


def cmd_prepare() -> None:
    config.set_seed()
    df = preprocessing.clean(data.load_raw())
    splits.make_test_split(df)
    train, test = splits.train_test(df)

    # Comprobaciones anti-fuga.
    overlap = set(train[config.GROUP_COL]) & set(test[config.GROUP_COL])
    assert not overlap, "Hay pacientes en train y test a la vez"

    X_tr, y_tr, g_tr = preprocessing.split_xy(train)
    prep = preprocessing.build_preprocessor().fit(X_tr)  # solo train
    n_feat = len(prep.get_feature_names_out())

    folds = []
    for k, (i_tr, i_va) in enumerate(splits.cv_splitter().split(X_tr, y_tr, g_tr)):
        assert not set(g_tr[i_tr]) & set(g_tr[i_va])
        folds.append({"fold": k, "n_train": len(i_tr), "n_val": len(i_va),
                      "prev_val": round(float(y_tr[i_va].mean()), 4)})

    summary = {
        "seed": config.SEED,
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "n_train": len(train), "n_test": len(test),
        "pacientes_train": int(train[config.GROUP_COL].nunique()),
        "pacientes_test": int(test[config.GROUP_COL].nunique()),
        "prevalencia_train": round(float(train[config.TARGET].mean()), 4),
        "prevalencia_test": round(float(test[config.TARGET].mean()), 4),
        "n_features_tras_preprocesar": n_feat,
        "folds_cv": folds,
    }
    out = splits.SPLIT_DIR / "resumen_particion.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="readmision")
    p.add_argument("command", choices=["diagnose", "prepare", "fuga", "cv", "tune", "final", "figures", "all"])
    args = p.parse_args(argv)
    if args.command in ("diagnose", "all"):
        cmd_diagnose()
    if args.command in ("prepare", "all"):
        cmd_prepare()
    if args.command in ("fuga", "all"):
        print(leakage.run())
    if args.command in ("cv", "all"):
        print(evaluation.main())
    if args.command in ("tune", "all"):
        print(tuning.run())
    if args.command in ("final", "all"):
        print(final.run())
    if args.command in ("figures", "all"):
        figures.run()


if __name__ == "__main__":
    main()
