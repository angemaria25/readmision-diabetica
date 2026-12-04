# Validación anidada (5 folds externos × 3 internos, 10 combinaciones por búsqueda)

| modelo   | recall@10     | recall@10_interno   | pr_auc        | roc_auc       | brier         |
|:---------|:--------------|:--------------------|:--------------|:--------------|:--------------|
| arbol    | 0.216 ± 0.009 | 0.219 ± 0.004       | 0.195 ± 0.009 | 0.646 ± 0.005 | 0.098 ± 0.000 |
| logreg   | 0.226 ± 0.011 | 0.226 ± 0.004       | 0.207 ± 0.008 | 0.661 ± 0.006 | 0.097 ± 0.001 |
| rf       | 0.234 ± 0.011 | 0.234 ± 0.004       | 0.227 ± 0.007 | 0.670 ± 0.005 | 0.097 ± 0.000 |
| hgb      | 0.242 ± 0.012 | 0.237 ± 0.005       | 0.230 ± 0.011 | 0.671 ± 0.006 | 0.096 ± 0.001 |

recall@10_interno = mejor puntuación de la búsqueda interna (optimista por selección).

## Comparaciones (t-test corregido, p ajustado por Holm)

| comparacion                              | metrica   |   dif_media |   ic95_inf |   ic95_sup |   p_corregido |   folds_a_favor |   folds_total |   p_holm |
|:-----------------------------------------|:----------|------------:|-----------:|-----------:|--------------:|----------------:|--------------:|---------:|
| arbol ajustado - arbol por defecto       | recall@10 |      0.0004 |    -0.0079 |     0.0087 |       0.895   |               3 |             5 |   1      |
| logreg ajustado - logreg por defecto     | recall@10 |      0.0002 |    -0.0065 |     0.0069 |       0.931   |               3 |             5 |   1      |
| rf ajustado - rf por defecto             | recall@10 |     -0.003  |    -0.0119 |     0.0059 |       0.405   |               1 |             5 |   1      |
| hgb ajustado - hgb por defecto           | recall@10 |      0.0011 |    -0.0054 |     0.0076 |       0.662   |               3 |             5 |   1      |
| arbol ajustado - regla_ingresos_previos  | recall@10 |      0.0096 |    -0.0017 |     0.0209 |       0.0772  |               5 |             5 |   0.541  |
| logreg ajustado - regla_ingresos_previos | recall@10 |      0.0198 |     0.0092 |     0.0305 |       0.0066  |               5 |             5 |   0.0792 |
| rf ajustado - regla_ingresos_previos     | recall@10 |      0.0274 |     0.0137 |     0.0411 |       0.00513 |               5 |             5 |   0.0666 |
| hgb ajustado - regla_ingresos_previos    | recall@10 |      0.0357 |     0.0163 |     0.0551 |       0.00696 |               5 |             5 |   0.0792 |
| logreg ajustado - arbol ajustado         | recall@10 |      0.0102 |     0.0029 |     0.0175 |       0.0178  |               5 |             5 |   0.16   |
| rf ajustado - arbol ajustado             | recall@10 |      0.0178 |     0.0068 |     0.0289 |       0.011   |               5 |             5 |   0.11   |
| hgb ajustado - arbol ajustado            | recall@10 |      0.0261 |     0.0158 |     0.0364 |       0.00213 |               5 |             5 |   0.0298 |
| rf ajustado - logreg ajustado            | recall@10 |      0.0076 |    -0.0032 |     0.0185 |       0.123   |               4 |             5 |   0.741  |
| hgb ajustado - logreg ajustado           | recall@10 |      0.0159 |     0.0002 |     0.0316 |       0.0486  |               5 |             5 |   0.389  |
| hgb ajustado - rf ajustado               | recall@10 |      0.0083 |    -0.0055 |     0.0221 |       0.171   |               4 |             5 |   0.856  |

## Hiperparámetros finales (búsqueda sobre todo el train)

```json
{
  "arbol": {
    "recall@10_cv_interna": 0.2177,
    "parametros": {
      "min_samples_leaf": 500,
      "max_depth": 6,
      "criterion": "entropy"
    }
  },
  "logreg": {
    "recall@10_cv_interna": 0.2288,
    "parametros": {
      "C": 0.679657809075816,
      "cat__min_frequency": 0.005
    }
  },
  "rf": {
    "recall@10_cv_interna": 0.2369,
    "parametros": {
      "n_estimators": 300,
      "min_samples_leaf": 20,
      "max_features": 0.2,
      "max_depth": 16
    }
  },
  "hgb": {
    "recall@10_cv_interna": 0.238,
    "parametros": {
      "l2_regularization": 0.0,
      "learning_rate": 0.06358606736176979,
      "max_iter": 200,
      "max_leaf_nodes": 15,
      "min_samples_leaf": 20
    }
  }
}
```
