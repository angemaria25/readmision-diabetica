# CP4 — Diseño experimental

*Angélica María Martínez Céspedez · Proyecto 2 — Estudio experimental. Tema: reingreso hospitalario en menos de 30 días en pacientes diabéticos. Datos: Diabetes 130-US Hospitals for Years 1999–2008 (UCI Machine Learning Repository).*

Reproducir: `python -m readmision.cli prepare` y `python -m readmision.cli cv`.
Resultados en `outputs/cv/`.

---

## 1. Preguntas

El uso previsto del modelo es **priorizar pacientes, en el momento del alta, para un programa de
seguimiento post-alta** (llamada, visita, revisión de medicación) con capacidad limitada. De ese uso
se derivan las preguntas del estudio:

- **P1.** ¿Un modelo entrenado con los datos del ingreso identifica a los pacientes que reingresarán
  en < 30 días **mejor que una regla simple** que un hospital ya podría aplicar (número de ingresos
  en el último año)?
- **P2.** ¿Cuánto rendimiento se gana al pasar de modelos interpretables (árbol, regresión
  logística) a ensambles (Random Forest, gradient boosting), y compensa la pérdida de
  explicabilidad?
- **P3.** ¿Se sostiene lo anterior después de ajustar hiperparámetros, en el test reservado y
  ante cambios en la población?

## 2. Unidad de análisis y población

- Unidad: **encuentro** (hospitalización), porque la decisión se toma en cada alta.
- Se excluyen las altas por fallecimiento u hospicio, que no pueden reingresar (ver CP3).
  Quedan **99 340 encuentros de 69 987 pacientes**, con una prevalencia de reingreso < 30 días del
  **11,4 %**.
- Objetivo binario: `<30` = 1; `>30` y `NO` = 0. Un reingreso a los 31 días cuenta como negativo
  porque esa es la definición del indicador hospitalario de 30 días, no por una razón clínica.

## 3. Esquema de partición

| Nivel | Esquema | Uso |
|---|---|---|
| Test reservado | 20 % de los **pacientes** (`GroupShuffleSplit`, semilla 42), congelado en `outputs/splits/test_patients.csv` | Estimación final, una sola vez |
| Desarrollo | `StratifiedGroupKFold` 5 folds × 3 repeticiones (semillas 42, 43, 44) sobre train → **15 estimaciones pareadas** por modelo | Comparar modelos y medir variabilidad |

- **Agrupación por paciente.** El 23,5 % de los pacientes tiene más de un encuentro. Partir por
  paciente reproduce el uso real, que es predecir para pacientes no vistos. En la CP3 se midió que,
  en este dataset, partir por fila no infla las métricas de forma apreciable. Aun así se mantiene
  el esquema agrupado, porque es el correcto por diseño y no tiene coste.
- **Estratificación.** Mantiene la prevalencia (~11,4 %) estable entre folds; con una clase
  minoritaria, folds desequilibrados añadirían varianza artificial.
- **Repetición.** Una sola partición en 5 folds da una estimación sensible a cómo cayeron los
  pacientes. Repetir con 3 semillas permite separar la variabilidad del modelo de la del reparto.

**Limitación.** El dataset no trae fechas, así que no hay partición temporal. La validación estima
el rendimiento sobre pacientes nuevos *de la misma época*, no sobre el futuro.

## 4. Métrica y costo del error

**Métrica principal: recall@10 %**, la fracción de los reingresos reales que cae dentro del 10 % de
altas con mayor riesgo predicho.

Justificación en términos de costo:

- **Falso negativo** (no se sigue a quien reingresa): reingreso potencialmente evitable, con coste
  clínico para el paciente y económico para el hospital (en EE. UU. los reingresos a 30 días están
  penalizados). Es el error caro.
- **Falso positivo** (se sigue a quien no lo necesitaba): ocupa una plaza del programa, que es
  limitada. Su coste es sobre todo el de **no dar esa plaza a otro paciente**.
- Como la capacidad es fija, la decisión real no es qué umbral de probabilidad usar, sino a quién
  del ranking atender. recall@k mide exactamente eso y no obliga a fijar un cociente de costes
  FN/FP que no se conoce con fiabilidad.
- k = 10 % es un supuesto de capacidad. También se reportan k = 5 % y 20 % para evaluar la
  sensibilidad a ese supuesto.
- Con k fijo, precision@k = recall@k × prevalencia / k, así que ambas ordenan igual a los modelos.

**Métricas secundarias:**

- **PR-AUC:** resumen sin umbral, adecuado al desbalance.
- **ROC-AUC:** resume la capacidad de discriminación en todo el ranking; es la métrica más habitual en clasificación binaria.
- **Brier:** mide la calibración, que importa si se comunica una "probabilidad de reingreso".

**Empates.** La regla basada en el número de ingresos genera muchos empates (0, 1, 2…). Para ella
se usa el recall **esperado** bajo desempate aleatorio, en vez de un orden arbitrario.

## 5. Baselines y modelos

| Nombre | Qué es | Papel |
|---|---|---|
| Orden aleatorio (`azar`) | todas las altas reciben la misma puntuación, así que el 10 % seleccionado es una muestra al azar | Nivel mínimo: sin usar información se alcanza en promedio el 10 % de los reingresos (recall@10 = 0,10) |
| Regla de ingresos previos (`regla_ingresos_previos`) | ordenar las altas por `number_inpatient`, el número de hospitalizaciones del paciente en el año anterior, de mayor a menor | **Baseline principal**: lo que un hospital podría aplicar sin modelo |
| `arbol` | árbol de decisión (profundidad 6, ≥ 100 casos por hoja) | El modelo más explicable: se lee como reglas |
| `logreg` | regresión logística L2 (C = 1) | Interpretable por coeficientes y bien calibrada |
| `rf` | Random Forest (300 árboles, ≥ 20 casos por hoja, `max_features = sqrt`) | Ensamble por promedio: reduce varianza, capta interacciones |
| `hgb` | HistGradientBoosting (lr 0,05, 300 iteraciones, 31 hojas, L2 = 1) | Ensamble secuencial: suele ser el más preciso en datos tabulares |

**Por qué estos cuatro modelos.** Recorren de forma ordenada el eje interpretabilidad–capacidad, que
es el compromiso real del problema: el ranking lo usaría personal clínico que tiene que poder
justificar a quién llama. Los cuatro admiten mezclas de variables numéricas y categóricas tras el
mismo preprocesamiento, y se entrenan en segundos o pocos minutos con 64 000 filas.

**Por qué dos baselines.** La regla de ingresos previos es la comparación exigente: responde a si
merece la pena construir un modelo frente a una regla que ya existe. El orden aleatorio no compite
con nadie; sirve como escala, porque indica cuánto aporta cada método por encima de no usar ninguna
información.

**Hiperparámetros.** Se fijaron a priori con valores habituales, sin mirar los resultados. Su
ajuste se realiza con validación anidada (documentada en la CP5), para no seleccionar y evaluar
sobre los mismos folds.

**Desbalance.** No se remuestrea ni se reponderan las clases. recall@k depende solo del **orden** de
las puntuaciones, y el remuestreo deforma las probabilidades (empeora el Brier). En la CP3 se mostró
además que remuestrear fuera del pipeline produce una fuga que infla el ROC-AUC en 0,10.

## 6. Protocolo de comparación

- Todos los modelos ven los **mismos folds**, así que las diferencias son pareadas fold a fold.
- Se reporta la media ± desviación estándar de las 15 estimaciones.
- **t-test de remuestreo corregido (Nadeau y Bengio, 2003).** Los folds comparten datos de
  entrenamiento, así que las 15 estimaciones no son independientes y el t-test ingenuo subestimaría
  la varianza. Se informa el IC 95 % de la diferencia y cuántos folds favorecen a cada modelo.
- **Corrección de Holm** por comparaciones múltiples. Se hacen 10 comparaciones por métrica (4
  modelos frente al baseline y 6 pares de modelos); sin corrección, alguna diferencia podría salir
  significativa por simple casualidad.

## 7. Resultados (validación cruzada en train, sin ajuste de hiperparámetros)

| Modelo | recall@10 | recall@5 | recall@20 | PR-AUC | ROC-AUC | Brier |
|---|---|---|---|---|---|---|
| Orden aleatorio | 0,100 ± 0,000 | 0,050 | 0,200 | 0,114 | 0,500 | — |
| Regla de ingresos previos | 0,206 ± 0,008 | 0,123 | 0,340 | 0,173 | 0,606 | — |
| Árbol | 0,217 ± 0,008 | 0,129 | 0,369 | 0,199 | 0,650 | 0,097 |
| Regresión logística | 0,226 ± 0,010 | 0,127 | 0,373 | 0,206 | 0,660 | 0,097 |
| Random Forest | 0,234 ± 0,010 | 0,138 | 0,389 | 0,224 | **0,672** | 0,097 |
| Gradient boosting | **0,243 ± 0,011** | **0,148** | **0,389** | **0,231** | 0,671 | **0,096** |

Diferencias en recall@10 (t-test corregido, IC 95 %, p ajustado por Holm). Abreviaturas: regla =
regla de ingresos previos, arbol = árbol, logreg = regresión logística, rf = Random Forest,
hgb = gradient boosting.

| Comparación | Diferencia | IC 95 % | Folds a favor | p Holm |
|---|---|---|---|---|
| arbol − regla | +0,011 | [+0,004, +0,018] | 15/15 | 0,020 |
| logreg − regla | +0,019 | [+0,010, +0,029] | 15/15 | 0,005 |
| rf − regla | +0,028 | [+0,017, +0,038] | 15/15 | < 0,001 |
| hgb − regla | +0,036 | [+0,024, +0,049] | 15/15 | < 0,001 |
| logreg − arbol | +0,008 | [−0,001, +0,017] | 13/15 | 0,13 |
| rf − logreg | +0,008 | [−0,001, +0,017] | 13/15 | 0,13 |
| rf − arbol | +0,017 | [+0,006, +0,027] | 15/15 | 0,020 |
| hgb − logreg | +0,017 | [+0,006, +0,028] | 13/15 | 0,020 |
| hgb − rf | +0,009 | [+0,003, +0,015] | 14/15 | 0,028 |
| hgb − arbol | +0,025 | [+0,015, +0,036] | 15/15 | 0,001 |

## 8. Qué permite y qué no permite concluir

**Permite:**

- **P1:** los cuatro modelos superan a la regla de ingresos previos en los 15 folds, pero **la
  ganancia es modesta**. Con capacidad para el 10 % de las altas, la regla alcanza a unos 21 de cada
  100 reingresos y el mejor modelo a unos 24. La señal predictiva del dataset es débil (ROC-AUC
  entre 0,65 y 0,67).
- **P2:** el rendimiento crece de forma ordenada con la capacidad del modelo (árbol < logística <
  RF < boosting). Sin embargo, logística frente a árbol y RF frente a logística **no se distinguen**
  con la evidencia disponible (IC que incluyen el 0, p Holm = 0,13): son alternativas igual de
  defendibles en recall@10. Solo el boosting se separa de forma consistente de los demás.
- RF y boosting empatan en ROC-AUC (diferencia −0,001, p = 0,35), pero el boosting es mejor en la
  parte alta del ranking (recall@5 y @10), que es la que importa para el uso previsto. Esto muestra
  que la elección de la métrica cambia la conclusión.
- La calibración (Brier ≈ 0,096–0,097) es prácticamente igual en todos los modelos.

**No permite:**

- Afirmar nada sobre el rendimiento **futuro**: sin fechas no hay validación temporal, y los datos
  son de 1999–2008, con prácticas clínicas y una codificación (ICD-9) ya reemplazadas por ICD-10.
- Afirmar que el seguimiento **evitaría** los reingresos: el modelo predice riesgo, no el efecto de
  una intervención.
- Generalizar a otros hospitales o países: los 130 hospitales son de EE. UU. y su selección no es
  aleatoria.
- Tomar estas cifras como el rendimiento final: son estimaciones de validación con hiperparámetros
  por defecto. La estimación final procede del test reservado, que no interviene en este diseño.
