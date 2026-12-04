# CP3 — Preparación de datos

*Angélica María Martínez Céspedez · Proyecto 2 — Estudio experimental. Tema: reingreso hospitalario en menos de 30 días en pacientes diabéticos. Datos: Diabetes 130-US Hospitals for Years 1999–2008 (UCI Machine Learning Repository).*

Reproducir: `python -m readmision.cli diagnose`, `... prepare` y `... fuga` (o `all`) → tablas en
`outputs/diagnostico/`, `outputs/splits/` y `outputs/fuga/`. Todas las cifras de este documento salen de esas tablas.

Esta entrega responde a cuatro puntos: (1) diagnóstico de calidad, (2) mecanismo de los datos
faltantes y estrategia elegida, (3) ruido y atípicos, y (4) pipeline sin fuga de información.

---

## 1. Diagnóstico de calidad

| Aspecto | Resultado |
|---|---|
| Tamaño | 101 766 encuentros (hospitalizaciones) × 50 columnas |
| Pacientes | 71 518 únicos; 16 773 (23,5 %) con más de un encuentro, hasta 40 |
| Duplicados | 0 filas duplicadas, 0 `encounter_id` repetidos |
| Columnas constantes | `examide`, `citoglipton` (sin información → se eliminan) |
| Objetivo | `NO` 53,9 % · `>30` 34,9 % · `<30` **11,2 %** → problema desbalanceado |
| Alta cardinalidad | `diag_1/2/3` (716–789 códigos ICD-9), `medical_specialty` (72) |

**Codificación del faltante.** El CSV marca los faltantes con `?`. Pero el valor `None` en
`A1Cresult` y `max_glu_serum` no es un faltante: significa *prueba no realizada*. pandas lo
convierte en NaN por defecto, lo que mezclaría "no se midió" con "no se sabe". La carga se hace
con `keep_default_na=False` para conservar esa diferencia.

**Faltantes disfrazados.** Los identificadores administrativos tienen códigos que significan
`NULL`, `Not Mapped` o `Not Available` (según `IDS_mapping.csv`). No aparecen como `?`, pero son
faltantes:

| Variable | Códigos | % de filas |
|---|---|---|
| `admission_type_id` | 5, 6, 8 | 10,2 % |
| `admission_source_id` | 9, 15, 17, 20, 21 | 6,9 % |
| `discharge_disposition_id` | 18, 25, 26 | 4,6 % |

**Población.** 2 423 altas (2,4 %) corresponden a fallecimiento u hospicio
(`discharge_disposition_id` ∈ {11, 13, 14, 19, 20, 21}). Esos pacientes no pueden reingresar, así
que incluirlos añadiría negativos triviales y distorsionaría la prevalencia. Se excluyen, junto con
3 filas con sexo `Unknown/Invalid`. Población final: **99 340 encuentros de 69 987 pacientes;
prevalencia del 11,4 %**.

## 2. Datos faltantes: mecanismo y estrategia

### Cómo se evaluó el mecanismo

Para cada variable con ausencias se construyó un indicador "falta / no falta" y se midió su
asociación con (a) el objetivo y (b) variables observadas (edad, tipo y origen del ingreso, destino
del alta), usando la **V de Cramér**. Con ~100 000 filas casi cualquier p-valor sale significativo,
así que el criterio es el tamaño del efecto, no el p-valor.

- Si la ausencia depende de variables observadas, **MCAR queda descartado**: al menos es MAR.
- MNAR (la ausencia depende del propio valor no observado) no se puede comprobar con los datos.
  Se argumenta desde el dominio: cómo se genera el dato en el hospital.

### Resultados y decisión por variable

| Variable | % ausente | Reingreso si falta / si está | Asociación con observadas (V máx.) | Mecanismo plausible | Estrategia |
|---|---|---|---|---|---|
| `weight` | 96,9 % | 11,2 % / 11,2 % | 0,12 (origen ingreso) | MAR por práctica de registro; sin relación con el objetivo | **Eliminar**: con un 3 % de valores no hay base para imputar y la ausencia no aporta señal |
| `medical_specialty` | 49,1 % | 11,6 % / 10,8 % | **0,30** (tipo ingreso) | MAR: depende de cómo ingresa el paciente (urgencias vs. programado) | **Categoría "Missing"**: la ausencia es informativa; imputar la moda inventaría una especialidad |
| `payer_code` | 39,6 % | 11,5 % / 10,9 % | **0,30** (destino alta) | MAR: ligado al circuito administrativo de cada hospital | **Categoría "Missing"** |
| `race` | 2,2 % | **8,3 %** / 11,2 % | 0,18 (origen ingreso) | MAR, con relación clara con el objetivo | **Categoría "Missing"** (imputar la moda borraría una diferencia de 3 puntos) |
| `A1Cresult` = None | 83,3 % | 11,4 % / **9,9 %** | 0,13 (edad) | **MNAR / estructural**: el médico decide pedir la prueba según el estado del paciente, parte del cual no se observa | **No se imputa**: "no medido" es un valor válido. Imputarlo inventaría un resultado de laboratorio |
| `max_glu_serum` = None | 94,7 % | 11,1 % / 12,4 % | **0,62** (origen ingreso) | Estructural: se mide sobre todo en urgencias | **No se imputa**: categoría "no medido" |
| IDs desconocidos | 4,6–10,2 % | sin diferencia relevante (p > 0,05) | 0,68 entre sí | Fallo de mapeo administrativo, común a los tres IDs | **Unificar en "Desconocido"** dentro de cada ID |
| `diag_1/2/3` | 0,02–1,4 % | — | — | Pocos diagnósticos registrados | **Categoría "Missing"** en el grupo diagnóstico |

**Por qué no se usó imputación estadística (media, KNN, MICE).** Las variables con muchos faltantes
son categóricas, y en todas la ausencia se asocia con el proceso clínico o administrativo. Imputar
supondría MCAR o MAR sobre variables que no se observan (p. ej. el hospital), y además ocultaría al
modelo una señal real: que falte un dato ya dice algo del paciente. El caso de A1C lo muestra:
cuando la prueba no se pidió, el reingreso es 1,6 puntos mayor, lo que es coherente con lo que
reporta Strack et al. (2014). Las variables numéricas no tienen faltantes, así que no fue necesario
imputarlas.

## 3. Ruido y atípicos

### Ruido e inconsistencias

| Comprobación | Filas | Tratamiento |
|---|---|---|
| Códigos ICD-9 inválidos | 0 | — |
| `time_in_hospital` fuera de [1, 14] | 0 | — |
| Sexo `Unknown/Invalid` | 3 | Se eliminan |
| Fallecido/hospicio con `readmitted` ≠ NO | 86 | Contradicción en la etiqueta; quedan fuera al excluir esa población |
| `change = Ch` sin ningún fármaco `Up/Down` | 19 308 (19 %) | No se trata como error: las columnas de fármacos solo distinguen subida (`Up`), bajada (`Down`), dosis estable (`Steady`) o no prescrito (`No`), de modo que un inicio o una suspensión de tratamiento no aparece como `Up/Down`. Se mantienen ambas variables |

**Ruido en la etiqueta.** Solo se observan los reingresos registrados en los hospitales de la base
de datos. Un paciente que reingresa en otro hospital queda como negativo. Este ruido es asimétrico
(produce falsos negativos en la etiqueta) y no se puede corregir. Su efecto es subestimar la
prevalencia real y, probablemente, el rendimiento alcanzable. Se declara como limitación.

**Granularidad de los diagnósticos.** Los ~750 códigos ICD-9 por columna son demasiado dispersos
para estimar un efecto por código. Se agrupan en 9 capítulos clínicos (circulatorio, respiratorio,
diabetes, etc.), siguiendo la agrupación de Strack et al. (2014). Los códigos V/E van a "Other".

### Atípicos

Se aplicó la regla de 1,5·IQR a las variables numéricas y se comparó la tasa de reingreso dentro y
fuera de los atípicos, para distinguir errores de casos extremos legítimos:

| Variable | % atípicos | Máx. | Reingreso atípicos / resto |
|---|---|---|---|
| `number_inpatient` | 6,9 % | 21 | **25,7 % / 10,1 %** |
| `number_emergency` | 11,2 % | 76 | **16,6 % / 10,5 %** |
| `number_outpatient` | 16,5 % | 42 | 13,6 % / 10,7 % |
| `num_medications` | 2,5 % | 81 | 12,2 % / 11,1 % |
| `time_in_hospital` | 2,2 % | 14 | 12,6 % / 11,1 % |

**Interpretación.** Los atípicos no son errores de registro: todos los valores son clínicamente
posibles. Son pacientes de alta utilización del sistema sanitario, y son justamente los de mayor
riesgo. Quien tiene un número atípico de ingresos previos reingresa 2,5 veces más.

**Decisión.**

- **No se eliminan ni se recortan.** Eliminarlos quitaría al grupo que más interesa detectar.
- Los tres conteos de cola larga (`number_inpatient`, `number_emergency`, `number_outpatient`;
  asimetría de 3,6 a 22,9) se transforman con `log1p` dentro del pipeline. Así un paciente con 76
  visitas a urgencias no domina los coeficientes de los modelos lineales. Los modelos de árboles no
  se ven afectados: la transformación es monótona y no cambia el orden de los valores.

## 4. Pipeline sin fuga de información

### Dos tipos de transformaciones

| Tipo | Ejemplos | Dónde se aplica |
|---|---|---|
| **Reglas fijas** (no aprenden de los datos) | excluir fallecidos, agrupar ICD-9, edad → punto medio, unificar códigos desconocidos, `log1p` | `preprocessing.clean` y `FunctionTransformer`, antes o dentro del pipeline: no pueden filtrar información |
| **Transformaciones aprendidas** | media y desviación del escalado, qué categorías son "raras" (`min_frequency` = 1 %) | Dentro de un `sklearn.Pipeline`: se ajustan **solo con el train de cada fold** |

### Fuga por paciente

El riesgo de fuga más evidente a priori no es el escalado, sino que **el mismo paciente aparezca
en train y en validación**. Sus encuentros comparten edad, raza, pagador, historial y medicación,
así que el modelo podría "reconocerlo" en lugar de generalizar. Por eso:

- El test (20 % de los **pacientes**) se separa una sola vez con semilla fija y se guarda en
  `outputs/splits/test_patients.csv`. No se usa hasta la evaluación final.
- La validación cruzada usa `StratifiedGroupKFold` por `patient_nbr`.
- `prepare` comprueba con `assert` que ningún paciente esté a la vez en train y test, ni en train y
  validación de ningún fold.

Resultado de la partición: 79 567 encuentros de train (55 989 pacientes) y 19 773 de test (13 998
pacientes), con prevalencias del 11,40 % y 11,35 %.

### Evidencia: cuánto infla la fuga

Para medir el efecto se entrenó el mismo modelo (HistGradientBoosting, mismas semillas, 2×5
folds sobre train) con tres esquemas de validación:

| Esquema | Pacientes compartidos train/val | Prevalencia val. | ROC-AUC | recall@10 |
|---|---|---|---|---|
| 1. Por paciente (el del estudio) | 0 | 11,4 % | 0,670 ± 0,005 | 0,241 ± 0,011 |
| 2. Por fila (ignora al paciente) | ~5 400 | 11,4 % | 0,670 ± 0,006 | 0,239 ± 0,009 |
| 3. Sobremuestreo de positivos **antes** de partir | ~9 000 | 50 % | **0,770 ± 0,005** | no comparable |

**Lectura de los resultados.**

- **Esquema 2 frente a 1:** en este dataset, partir por fila **no** produce una inflación medible
  (diferencia de 0,000 en ROC-AUC, muy por debajo de la variabilidad entre folds). Una explicación
  plausible es que el modelo no recibe ningún identificador del paciente y que encuentros distintos
  del mismo paciente difieren lo suficiente (diagnóstico, medicación, duración) como para que no
  pueda "reconocerlo". Aun así se mantiene la partición por paciente: es la que corresponde al uso
  real (predecir para pacientes nuevos), no cuesta nada y evita depender de que la fuga sea pequeña.
- **Esquema 3:** sobremuestrear antes de partir pone copias idénticas de un mismo encuentro en
  train y validación. El modelo las memoriza y el ROC-AUC sube 0,10 sin ninguna mejora real.
  Es la fuga más grave observada. Por eso el estudio no remuestrea. Si se quisiera hacerlo, tendría que ir dentro del pipeline y aplicarse solo
  al train de cada fold.

### Otras fuentes de fuga revisadas

- **Fuga temporal del objetivo:** ninguna variable se registra después del alta. `readmitted` es
  solo la etiqueta. `discharge_disposition_id` se conoce en el momento del alta, que es cuando se
  tomaría la decisión.
- **Selección de variables con todo el dataset:** no se hizo. Las únicas columnas eliminadas lo
  fueron por reglas fijas (identificadores, constantes y `weight` por su 97 % de ausencia), no por
  su relación con el objetivo.

## Limitaciones de la preparación

- Sin identificador de hospital, no se puede modelar ni controlar que los faltantes dependan del
  centro.
- Sin fechas, no se puede comprobar si la calidad del registro cambió entre 1999 y 2008.
- El ruido de la etiqueta (reingresos en otros hospitales) no es corregible y probablemente hace
  que el rendimiento medido sea inferior al real.
