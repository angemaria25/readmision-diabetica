"""Figuras del informe (SVG en docs/figuras/), generadas solo a partir de outputs/."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config, metrics  # noqa: E402

FIG = config.ROOT / "docs" / "figuras"
FINAL = config.OUTPUTS_DIR / "final"

# Color fijo por modelo (mismo en todas las figuras). Baselines en grises.
COLORS = {"arbol": "#f2a600", "logreg": "#257de0", "rf": "#00b894", "hgb": "#f47230",
          "regla_ingresos_previos": "#666666", "azar": "#b5b5b5"}
LABELS = {"arbol": "Árbol", "logreg": "Reg. logística", "rf": "Random Forest",
          "hgb": "Gradient boosting", "regla_ingresos_previos": "Regla de ingresos previos",
          "azar": "Orden aleatorio"}
MODELS = ["arbol", "logreg", "rf", "hgb"]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": MUTED,
    "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none",
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
})


def _save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, format="svg", bbox_inches="tight")
    plt.close(fig)


def fig_recall_curve(pred: pd.DataFrame):
    """recall@k en test para k de 1 % a 50 %: cuánto se captura según la capacidad."""
    ks = np.linspace(0.01, 0.50, 50)
    y = pred["y"].to_numpy()
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    for n in ["azar", "regla_ingresos_previos", *MODELS]:
        r = [metrics.recall_at_k(y, pred[n].to_numpy(), k) for k in ks]
        style = {"azar": ":", "regla_ingresos_previos": "--"}.get(n, "-")
        ax.plot(ks * 100, np.array(r) * 100, style, color=COLORS[n], lw=2, label=LABELS[n])
    ax.axvline(10, color=MUTED, lw=0.8)
    ax.text(10.6, 3, "capacidad\nsupuesta (10 %)", color=MUTED, fontsize=7.5, va="bottom")
    ax.set_xlabel("% de altas con mayor riesgo que recibe seguimiento (k)")
    ax.set_ylabel("% de reingresos <30 d alcanzados")
    ax.set_xlim(0, 50)
    ax.set_ylim(0, 75)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", ncol=2)
    _save(fig, "fig1_recall_k.svg")


def fig_comparison(test: pd.DataFrame, nested: pd.DataFrame, cv: pd.DataFrame):
    """recall@10: CV por defecto (CP4), validación anidada (CP5) y test con IC 95 %."""
    order = ["regla_ingresos_previos", *MODELS]
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    for i, n in enumerate(order):
        t = test.set_index("modelo").loc[n]
        ax.plot([t["recall@10_ic_inf"] * 100, t["recall@10_ic_sup"] * 100], [i, i],
                color=COLORS[n], lw=2, solid_capstyle="round")
        ax.plot(t["recall@10"] * 100, i, "o", color=COLORS[n], ms=8, mec="white", mew=1.5,
                label="Test (IC 95 %)" if i == 0 else None)
        d = cv[(cv.modelo == n)]["recall@10"].mean() * 100
        ax.plot(d, i + 0.28, "^", color=MUTED, ms=5, mfc="white",
                label="CV 5×3, hiperparámetros por defecto" if i == 0 else None)
        if n in MODELS:
            m = nested[nested.modelo == n]["recall@10"].mean() * 100
            ax.plot(m, i - 0.28, "s", color=MUTED, ms=5,
                    label="CV anidada, ajustado" if i == 1 else None)
    ax.axvline(10, color=COLORS["azar"], ls=":", lw=1.2)
    ax.text(10.2, len(order) - 0.6, "orden aleatorio", color=MUTED, fontsize=7.5)
    ax.set_yticks(range(len(order)), [LABELS[n] for n in order])
    ax.set_xlabel("recall@10 (% de reingresos en el 10 % de mayor riesgo)")
    ax.set_xlim(8, 30)
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=3)
    _save(fig, "fig2_comparacion.svg")


def fig_calibration(calib: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    lim = max(calib["prob_media"].max(), calib["tasa_observada"].max()) * 1.08
    ax.plot([0, lim], [0, lim], color=MUTED, lw=0.8, ls="--")
    for n in ["logreg", "hgb"]:
        c = calib[calib.modelo == n]
        ax.plot(c["prob_media"], c["tasa_observada"], "-o", color=COLORS[n], lw=2, ms=4,
                label=LABELS[n])
    ax.set_xlabel("Probabilidad predicha (media del decil)")
    ax.set_ylabel("Tasa observada de reingreso")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    _save(fig, "fig3_calibracion.svg")


def run() -> None:
    pred = pd.read_csv(FINAL / "predicciones_test.csv")
    test = pd.read_csv(FINAL / "metricas_test.csv")
    nested = pd.read_csv(config.OUTPUTS_DIR / "ajuste" / "anidada_folds.csv")
    cv = pd.read_csv(config.OUTPUTS_DIR / "cv" / "resultados_folds.csv")
    calib = pd.read_csv(FINAL / "calibracion.csv")
    fig_recall_curve(pred)
    fig_comparison(test, nested, cv)
    fig_calibration(calib)
    print(f"Figuras en {FIG}")
