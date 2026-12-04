"""Baselines y modelos candidatos.

Baselines (lo que un modelo tiene que superar para justificar su existencia):

- ``azar`` (orden aleatorio): puntuación constante; con desempate aleatorio su
  recall@k esperado es exactamente k (10 % al 10 %). Marca el nivel que
  corresponde a no usar ninguna información.
- ``regla_ingresos_previos``: ordena por ``number_inpatient`` (hospitalizaciones
  en el año anterior), una regla que un hospital podría aplicar sin modelo. Si
  un modelo no la supera con claridad, no aporta.

Candidatos (hiperparámetros fijados a priori; el ajuste fino es CP5), ordenados
de más a menos interpretable:

- ``arbol``: árbol de decisión de profundidad 6. Se puede imprimir como reglas
  y explicar a personal clínico; poca capacidad.
- ``logreg``: regresión logística L2. Interpretable (coeficientes = efecto de
  cada variable), produce probabilidades bien calibradas.
- ``rf``: Random Forest. Promedia muchos árboles profundos: reduce varianza y
  captura interacciones; se pierde la lectura directa del modelo.
- ``hgb``: HistGradientBoosting. Árboles secuenciales que corrigen los errores
  de los anteriores; suele ser el más preciso en datos tabulares.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from . import config
from .preprocessing import make_pipeline


class ScoreRule(BaseEstimator, ClassifierMixin):
    """Puntúa con una columna cruda (o constante si ``column`` es None).

    No aprende nada: ``fit`` solo registra las clases. ``predict_proba``
    devuelve la puntuación en la columna 1 (no es una probabilidad calibrada).
    """

    def __init__(self, column: str | None = None):
        self.column = column

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X):
        s = np.zeros(len(X)) if self.column is None else X[self.column].to_numpy(float)
        return np.column_stack([-s, s])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] > 0).astype(int)


def get_models(seed: int = config.SEED) -> dict[str, tuple[object, bool]]:
    """Nombre -> (estimador, salida_es_probabilidad)."""
    return {
        "azar": (ScoreRule(None), False),
        "regla_ingresos_previos": (ScoreRule("number_inpatient"), False),
        "arbol": (
            make_pipeline(DecisionTreeClassifier(
                max_depth=6, min_samples_leaf=100, random_state=seed,
            )),
            True,
        ),
        "logreg": (
            make_pipeline(LogisticRegression(C=1.0, max_iter=2000)),
            True,
        ),
        "rf": (
            make_pipeline(RandomForestClassifier(
                n_estimators=300, min_samples_leaf=20, max_features="sqrt",
                n_jobs=-1, random_state=seed,
            )),
            True,
        ),
        "hgb": (
            make_pipeline(HistGradientBoostingClassifier(
                learning_rate=0.05, max_iter=300, max_leaf_nodes=31,
                l2_regularization=1.0, early_stopping=False, random_state=seed,
            )),
            True,
        ),
    }
