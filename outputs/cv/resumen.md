# Resultados de validación cruzada (solo train)

3 repeticiones × 5 folds agrupados por paciente = 15 estimaciones por modelo. Media ± desviación estándar entre folds.

| modelo                 | recall@10     | recall@5      | recall@20     | pr_auc        | roc_auc       | brier         |
|:-----------------------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|
| azar                   | 0.100 ± 0.000 | 0.050 ± 0.000 | 0.200 ± 0.000 | 0.114 ± 0.000 | 0.500 ± 0.000 | —             |
| regla_ingresos_previos | 0.206 ± 0.008 | 0.123 ± 0.007 | 0.340 ± 0.008 | 0.173 ± 0.006 | 0.606 ± 0.005 | —             |
| arbol                  | 0.217 ± 0.008 | 0.129 ± 0.007 | 0.369 ± 0.008 | 0.199 ± 0.006 | 0.650 ± 0.005 | 0.097 ± 0.000 |
| logreg                 | 0.226 ± 0.010 | 0.127 ± 0.009 | 0.373 ± 0.008 | 0.206 ± 0.008 | 0.660 ± 0.007 | 0.097 ± 0.000 |
| rf                     | 0.234 ± 0.010 | 0.138 ± 0.007 | 0.389 ± 0.010 | 0.224 ± 0.009 | 0.672 ± 0.007 | 0.097 ± 0.000 |
| hgb                    | 0.243 ± 0.011 | 0.148 ± 0.008 | 0.389 ± 0.010 | 0.231 ± 0.009 | 0.671 ± 0.006 | 0.096 ± 0.001 |

## Comparaciones pareadas (t-test corregido de Nadeau–Bengio, p ajustado por Holm)

| comparacion                     | metrica   |   dif_media |   ic95_inf |   ic95_sup |   p_corregido |   folds_a_favor |   folds_total |   p_holm |
|:--------------------------------|:----------|------------:|-----------:|-----------:|--------------:|----------------:|--------------:|---------:|
| arbol - regla_ingresos_previos  | pr_auc    |      0.0259 |     0.0221 |     0.0298 |      9.06e-10 |              15 |            15 | 7.25e-09 |
| hgb - arbol                     | pr_auc    |      0.0314 |     0.0242 |     0.0386 |      2.17e-07 |              15 |            15 | 1.3e-06  |
| hgb - logreg                    | pr_auc    |      0.0249 |     0.0185 |     0.0312 |      7.86e-07 |              15 |            15 | 3.15e-06 |
| hgb - regla_ingresos_previos    | pr_auc    |      0.0574 |     0.0498 |     0.0649 |      1.67e-10 |              15 |            15 | 1.5e-09  |
| hgb - rf                        | pr_auc    |      0.0073 |     0.0032 |     0.0115 |      0.00207  |              15 |            15 | 0.00413  |
| logreg - arbol                  | pr_auc    |      0.0066 |     0.0005 |     0.0126 |      0.0358   |              14 |            15 | 0.0358   |
| logreg - regla_ingresos_previos | pr_auc    |      0.0325 |     0.0269 |     0.0381 |      5.83e-09 |              15 |            15 | 4.08e-08 |
| rf - arbol                      | pr_auc    |      0.0241 |     0.0175 |     0.0307 |      1.7e-06  |              15 |            15 | 5.09e-06 |
| rf - logreg                     | pr_auc    |      0.0175 |     0.0133 |     0.0218 |      4.03e-07 |              15 |            15 | 2.02e-06 |
| rf - regla_ingresos_previos     | pr_auc    |      0.05   |     0.0441 |     0.056  |      4.46e-11 |              15 |            15 | 4.46e-10 |
| arbol - regla_ingresos_previos  | recall@10 |      0.0111 |     0.0044 |     0.0179 |      0.00333  |              15 |            15 | 0.02     |
| hgb - arbol                     | recall@10 |      0.0252 |     0.0146 |     0.0357 |      0.000154 |              15 |            15 | 0.00123  |
| hgb - logreg                    | recall@10 |      0.0169 |     0.0061 |     0.0278 |      0.00486  |              13 |            15 | 0.02     |
| hgb - regla_ingresos_previos    | recall@10 |      0.0363 |     0.0238 |     0.0488 |      2.12e-05 |              15 |            15 | 0.000212 |
| hgb - rf                        | recall@10 |      0.0087 |     0.0025 |     0.0149 |      0.00941  |              14 |            15 | 0.0282   |
| logreg - arbol                  | recall@10 |      0.0082 |    -0.0007 |     0.0171 |      0.0673   |              13 |            15 | 0.132    |
| logreg - regla_ingresos_previos | recall@10 |      0.0194 |     0.0098 |     0.0289 |      0.000645 |              15 |            15 | 0.00452  |
| rf - arbol                      | recall@10 |      0.0165 |     0.0064 |     0.0265 |      0.00351  |              15 |            15 | 0.02     |
| rf - logreg                     | recall@10 |      0.0082 |    -0.0006 |     0.0171 |      0.066    |              13 |            15 | 0.132    |
| rf - regla_ingresos_previos     | recall@10 |      0.0276 |     0.0171 |     0.0381 |      5.99e-05 |              15 |            15 | 0.000539 |
| arbol - regla_ingresos_previos  | roc_auc   |      0.0438 |     0.0391 |     0.0484 |      8.9e-12  |              15 |            15 | 6.23e-11 |
| hgb - arbol                     | roc_auc   |      0.0207 |     0.0166 |     0.0249 |      3.76e-08 |              15 |            15 | 2.26e-07 |
| hgb - logreg                    | roc_auc   |      0.0105 |     0.0069 |     0.0141 |      1.9e-05  |              15 |            15 | 5.71e-05 |
| hgb - regla_ingresos_previos    | roc_auc   |      0.0645 |     0.0601 |     0.0689 |      2.35e-14 |              15 |            15 | 2.35e-13 |
| hgb - rf                        | roc_auc   |     -0.0013 |    -0.0042 |     0.0016 |      0.35     |               3 |            15 | 0.35     |
| logreg - arbol                  | roc_auc   |      0.0102 |     0.0045 |     0.0159 |      0.00179  |              15 |            15 | 0.00358  |
| logreg - regla_ingresos_previos | roc_auc   |      0.054  |     0.0487 |     0.0593 |      3.06e-12 |              15 |            15 | 2.45e-11 |
| rf - arbol                      | roc_auc   |      0.022  |     0.0174 |     0.0267 |      8.26e-08 |              15 |            15 | 4.13e-07 |
| rf - logreg                     | roc_auc   |      0.0118 |     0.0083 |     0.0154 |      4.8e-06  |              15 |            15 | 1.92e-05 |
| rf - regla_ingresos_previos     | roc_auc   |      0.0658 |     0.0604 |     0.0713 |      3.15e-13 |              15 |            15 | 2.83e-12 |
