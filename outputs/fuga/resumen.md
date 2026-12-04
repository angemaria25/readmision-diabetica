# Experimento de fuga (hgb, 2×5 folds, solo train)

En el esquema 3 la prevalencia de validación es ~50 %: solo ROC-AUC es comparable.

| esquema                         |   pacientes_compartidos_mean |   pacientes_compartidos_std |   prevalencia_val_mean |   prevalencia_val_std |   recall@10_mean |   recall@10_std |   pr_auc_mean |   pr_auc_std |   roc_auc_mean |   roc_auc_std |
|:--------------------------------|-----------------------------:|----------------------------:|-----------------------:|----------------------:|-----------------:|----------------:|--------------:|-------------:|---------------:|--------------:|
| 1_por_paciente (sin fuga)       |                          0   |                      0      |                  0.114 |                     0 |           0.241  |          0.0107 |        0.2299 |       0.0079 |         0.6703 |        0.0046 |
| 2_por_fila                      |                       5408.4 |                     47.2398 |                  0.114 |                     0 |           0.2394 |          0.0093 |        0.2302 |       0.0055 |         0.67   |        0.0063 |
| 3_sobremuestreo_antes_de_partir |                       9006.6 |                     48.3464 |                  0.5   |                     0 |           0.1737 |          0.0015 |        0.756  |       0.0048 |         0.77   |        0.0049 |
