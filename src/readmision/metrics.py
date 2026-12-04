"""Métricas del estudio.

Métrica principal: **recall@k** — fracción de los reingresos <30 días que caen
dentro del k % de altas con mayor riesgo predicho. Responde a la pregunta
operativa: "si el programa de seguimiento post-alta solo puede atender al k %
de los pacientes, ¿cuántos de los que van a reingresar alcanzamos?".

Con k fijo, recall@k y precision@k son proporcionales (precision@k =
recall@k · positivos / n_k), así que elegir uno u otro no cambia el ranking de
modelos; recall@k es más fácil de comunicar.

Empates: si varios pacientes tienen la misma puntuación justo en el corte (lo
que ocurre con reglas simples como "nº de ingresos previos"), se usa el valor
ESPERADO bajo desempate aleatorio, en vez de un orden arbitrario.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

K_PRIMARY = 0.10
K_SECONDARY = (0.05, 0.20)


def captured_at_k(y_true, scores, k: float) -> float:
    """Nº esperado de positivos dentro del top-k (con desempate aleatorio)."""
    y = np.asarray(y_true)
    s = np.asarray(scores, dtype=float)
    n_k = int(round(k * len(s)))
    if n_k == 0:
        return 0.0
    thr = np.sort(s)[::-1][n_k - 1]  # puntuación del último admitido
    above = s > thr
    tied = s == thr
    slots = n_k - above.sum()  # plazas que se reparten entre los empatados
    return float(y[above].sum() + y[tied].sum() * slots / tied.sum())


def recall_at_k(y_true, scores, k: float = K_PRIMARY) -> float:
    return captured_at_k(y_true, scores, k) / np.sum(y_true)


def precision_at_k(y_true, scores, k: float = K_PRIMARY) -> float:
    return captured_at_k(y_true, scores, k) / round(k * len(scores))


def all_metrics(y_true, scores, is_proba: bool = True) -> dict[str, float]:
    out = {
        "recall@10": recall_at_k(y_true, scores, 0.10),
        "recall@5": recall_at_k(y_true, scores, 0.05),
        "recall@20": recall_at_k(y_true, scores, 0.20),
        "precision@10": precision_at_k(y_true, scores, 0.10),
        "pr_auc": average_precision_score(y_true, scores),
        "roc_auc": roc_auc_score(y_true, scores),
    }
    # Brier solo tiene sentido si la salida es una probabilidad.
    out["brier"] = brier_score_loss(y_true, scores) if is_proba else np.nan
    return out
