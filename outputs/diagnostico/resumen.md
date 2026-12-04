# Diagnóstico de datos — Diabetes 130-US hospitals (1999–2008)

- Encuentros (filas): **101,766**, columnas: **50**
- Pacientes únicos: **71,518**; pacientes con >1 encuentro: **16,773** (23.5 %); máximo: 40 encuentros
- Columnas constantes: examide, citoglipton
- Tras limpieza: **99,340** filas, prevalencia <30 = **11.39 %**

## Variable objetivo (cruda)

| readmitted   |     n |   pct |
|:-------------|------:|------:|
| NO           | 54864 | 53.91 |
| >30          | 35545 | 34.93 |
| <30          | 11357 | 11.16 |

## Faltantes: explícitos ('?'), no medidos ('None') y disfrazados (códigos)

| columna                  |   faltante_? |   pct_faltante |   no_medido_None |   pct_no_medido |   codigo_desconocido |   pct_desconocido |
|:-------------------------|-------------:|---------------:|-----------------:|----------------:|---------------------:|------------------:|
| weight                   |        98569 |          96.86 |                0 |            0    |                    0 |              0    |
| medical_specialty        |        49949 |          49.08 |                0 |            0    |                    0 |              0    |
| payer_code               |        40256 |          39.56 |                0 |            0    |                    0 |              0    |
| race                     |         2273 |           2.23 |                0 |            0    |                    0 |              0    |
| diag_3                   |         1423 |           1.4  |                0 |            0    |                    0 |              0    |
| diag_2                   |          358 |           0.35 |                0 |            0    |                    0 |              0    |
| diag_1                   |           21 |           0.02 |                0 |            0    |                    0 |              0    |
| max_glu_serum            |            0 |           0    |            96420 |           94.75 |                    0 |              0    |
| A1Cresult                |            0 |           0    |            84748 |           83.28 |                    0 |              0    |
| admission_type_id        |            0 |           0    |                0 |            0    |                10396 |             10.22 |
| admission_source_id      |            0 |           0    |                0 |            0    |                 7067 |              6.94 |
| discharge_disposition_id |            0 |           0    |                0 |            0    |                 4680 |              4.6  |

## Ausencia vs. objetivo

| variable                               |   pct_ausente |   tasa_<30_si_ausente |   tasa_<30_si_presente |   V_cramer |   p_valor |
|:---------------------------------------|--------------:|----------------------:|-----------------------:|-----------:|----------:|
| weight                                 |         96.86 |                 11.16 |                  11.17 |     0      |   0.99    |
| payer_code                             |         39.56 |                 11.49 |                  10.94 |     0.0086 |   0.0062  |
| medical_specialty                      |         49.08 |                 11.57 |                  10.76 |     0.0129 |   3.8e-05 |
| race                                   |          2.23 |                  8.27 |                  11.23 |     0.0139 |   9.7e-06 |
| A1Cresult (no medido)                  |         83.28 |                 11.42 |                   9.85 |     0.0187 |   2.6e-09 |
| max_glu_serum (no medido)              |         94.75 |                 11.09 |                  12.36 |     0.009  |   0.0041  |
| admission_type_id (desconocido)        |         10.22 |                 10.66 |                  11.22 |     0.0054 |   0.086   |
| discharge_disposition_id (desconocido) |          4.6  |                 11.77 |                  11.13 |     0.0043 |   0.17    |
| admission_source_id (desconocido)      |          6.94 |                 10.49 |                  11.21 |     0.0059 |   0.062   |

## Ausencia vs. variables observadas (V de Cramér)

| variable                               |   edad |   tipo_ingreso |   origen_ingreso |   destino_alta |   pagador_falta |   ingresos_previos>0 |
|:---------------------------------------|-------:|---------------:|-----------------:|---------------:|----------------:|---------------------:|
| weight                                 |  0.023 |          0.097 |            0.115 |          0.06  |           0.044 |                0.002 |
| payer_code                             |  0.099 |          0.3   |            0.274 |          0.296 |           1     |                0.021 |
| medical_specialty                      |  0.054 |          0.301 |            0.205 |          0.162 |           0.137 |                0.009 |
| race                                   |  0.01  |          0.051 |            0.178 |          0.045 |           0.048 |                0.043 |
| A1Cresult (no medido)                  |  0.133 |          0.1   |            0.113 |          0.066 |           0.009 |                0.079 |
| max_glu_serum (no medido)              |  0.049 |          0.588 |            0.624 |          0.192 |           0.119 |                0.019 |
| admission_type_id (desconocido)        |  0.024 |          1     |            0.683 |          0.309 |           0.207 |                0.014 |
| discharge_disposition_id (desconocido) |  0.029 |          0.163 |            0.133 |          1     |           0.269 |                0.007 |
| admission_source_id (desconocido)      |  0.031 |          0.675 |            1     |          0.171 |           0.191 |                0.009 |

## Ruido e inconsistencias

| comprobacion                                            |   n_filas |    pct |
|:--------------------------------------------------------|----------:|-------:|
| Filas duplicadas exactas                                |         0 |  0     |
| encounter_id repetido                                   |         0 |  0     |
| gender = Unknown/Invalid                                |         3 |  0.003 |
| Alta por fallecimiento/hospicio (no puede reingresar)   |      2423 |  2.381 |
| Fallecido/hospicio con readmitted != NO (inconsistente) |        86 |  0.085 |
| diag_1: código no numérico ni V/E (inválido)            |         0 |  0     |
| diag_2: código no numérico ni V/E (inválido)            |         0 |  0     |
| diag_3: código no numérico ni V/E (inválido)            |         0 |  0     |
| time_in_hospital fuera de [1, 14]                       |         0 |  0     |
| num_medications = 0 con diabetesMed = Yes               |         0 |  0     |
| change = Ch sin ningún fármaco Up/Down                  |     19308 | 18.973 |

## Atípicos (regla 1.5·IQR)

| columna            |   min |   q1 |   mediana |   q3 |   p99 |   max |   pct_atipicos_IQR |   asimetria |   tasa_<30_atipicos |   tasa_<30_resto |
|:-------------------|------:|-----:|----------:|-----:|------:|------:|-------------------:|------------:|--------------------:|-----------------:|
| time_in_hospital   |     1 |    2 |         4 |    6 |    14 |    14 |               2.21 |        1.13 |               12.61 |            11.13 |
| num_lab_procedures |     1 |   31 |        44 |   57 |    85 |   132 |               0.14 |       -0.24 |               11.19 |            11.16 |
| num_procedures     |     0 |    0 |         1 |    2 |     6 |     6 |               4.87 |        1.32 |                9.59 |            11.24 |
| num_medications    |     1 |   10 |        15 |   20 |    43 |    81 |               2.51 |        1.33 |               12.2  |            11.13 |
| number_diagnoses   |     1 |    6 |         8 |    9 |     9 |    16 |               0.28 |       -0.88 |                7.12 |            11.17 |
| number_outpatient  |     0 |    0 |         0 |    0 |     5 |    42 |              16.45 |        8.83 |               13.63 |            10.67 |
| number_emergency   |     0 |    0 |         0 |    0 |     3 |    76 |              11.19 |       22.86 |               16.6  |            10.47 |
| number_inpatient   |     0 |    0 |         0 |    1 |     6 |    21 |               6.93 |        3.61 |               25.66 |            10.08 |

## Cardinalidad de variables categóricas

|                          |   n_categorias |
|:-------------------------|---------------:|
| diag_3                   |            789 |
| diag_2                   |            748 |
| diag_1                   |            716 |
| medical_specialty        |             72 |
| payer_code               |             17 |
| age                      |             10 |
| weight                   |              9 |
| race                     |              5 |
| glyburide-metformin      |              4 |
| max_glu_serum            |              4 |
| A1Cresult                |              4 |
| metformin                |              4 |
| repaglinide              |              4 |
| nateglinide              |              4 |
| chlorpropamide           |              4 |
| glimepiride              |              4 |
| glipizide                |              4 |
| pioglitazone             |              4 |
| glyburide                |              4 |
| acarbose                 |              4 |
| rosiglitazone            |              4 |
| miglitol                 |              4 |
| insulin                  |              4 |
| gender                   |              3 |
| tolazamide               |              3 |
| readmitted               |              3 |
| acetohexamide            |              2 |
| tolbutamide              |              2 |
| troglitazone             |              2 |
| metformin-rosiglitazone  |              2 |
| metformin-pioglitazone   |              2 |
| glimepiride-pioglitazone |              2 |
| glipizide-metformin      |              2 |
| change                   |              2 |
| diabetesMed              |              2 |
| citoglipton              |              1 |
| examide                  |              1 |
