# Predicción de reingreso hospitalario a 30 días en pacientes diabéticos

### Angélica María Martínez Céspedez

Proyecto 2 — Estudio experimental · Elementos de Inteligencia Artificial · Ciencia de Datos, curso 2026-2027.

## 1. Problema y preguntas

Los reingresos a menos de 30 días del alta son un indicador de calidad hospitalaria y un coste
evitable en parte. Los programas de seguimiento post-alta (llamadas, visitas, revisión de
medicación) tienen capacidad limitada, así que la pregunta práctica no es "¿reingresará este
paciente?" sino **"¿a quiénes conviene atender primero?"**. El estudio plantea dos preguntas:

- **P1.** ¿Un modelo entrenado con los datos del ingreso prioriza mejor que una regla simple que un
  hospital ya podría aplicar (ordenar por número de ingresos en el último año)?
- **P2.** ¿Cuánto se gana al pasar de modelos interpretables (árbol, regresión logística) a
  ensambles (Random Forest, gradient boosting), y compensa la pérdida de explicabilidad?

Datos: conjunto *Diabetes 130-US Hospitals for Years 1999–2008*, publicado en el repositorio UCI
Machine Learning Repository (Strack et al., 2014). Contiene 101 766 hospitalizaciones de pacientes diabéticos con 50 variables: demografía, ingreso, diagnósticos
ICD-9, laboratorio, medicación e historial de visitas.

## 2. Preparación de datos

- **Población.** Se excluyen las altas por fallecimiento u hospicio (2,4 %), que no pueden
  reingresar. Quedan 99 340 encuentros de 69 987 pacientes. El objetivo es binario (`<30` frente a
  `>30` o `NO`), con una prevalencia del **11,4 %**.
- **Faltantes y su mecanismo.** Se distinguieron tres tipos: explícitos (`?`), "prueba no
  realizada" (`None` en HbA1c y glucosa, que pandas convierte en NaN por defecto) y **disfrazados**
  (códigos *NULL/Not Mapped* en los identificadores administrativos, entre el 4,6 % y el 10,2 %).
  Para cada indicador de ausencia se midió su asociación (V de Cramér) con el objetivo y con
  variables observadas:
  - La ausencia de especialidad médica (49 %) y de pagador (40 %) depende del tipo y origen del
    ingreso (V ≈ 0,30): se descarta MCAR.
  - No medir HbA1c (83 %) es una decisión clínica (MNAR/estructural) y se asocia con más reingresos
    (11,4 % frente a 9,9 %).
  - **Estrategia:** conservar la ausencia como categoría en lugar de imputarla, porque imputar
    inventaría valores y borraría una señal real. `weight` (97 % faltante y sin relación con el
    objetivo) se elimina.
- **Ruido y atípicos.**
  - No hay duplicados ni códigos inválidos. Hay 86 etiquetas contradictorias (fallecidos con
    reingreso), que quedan fuera con la exclusión de población.
  - Los atípicos de los conteos de visitas no son errores, sino pacientes de alta utilización, que
    reingresan 2,5 veces más (25,7 % frente a 10,1 %). Se conservan, con `log1p` dentro del pipeline.
  - Los ~750 códigos ICD-9 se agrupan en 9 capítulos clínicos, según Strack et al. (2014).
- **Pipeline sin fuga.**
  - Las reglas fijas se aplican antes de partir. Lo que aprende de los datos (escalado, agrupación
    de categorías raras) va dentro de un `Pipeline` ajustado solo con el train de cada fold.
  - Toda partición se hace **por paciente** (el 23,5 % tiene varios encuentros).
  - Un experimento de control mostró que partir por fila no infla las métricas en este dataset. En
    cambio, **sobremuestrear antes de partir sube el ROC-AUC de 0,67 a 0,77 sin ninguna mejora
    real**, por lo que el estudio no remuestrea.

## 3. Diseño experimental

- **Partición.** Un 20 % de los pacientes se reserva como test (semilla fija) y se usa una sola
  vez. Sobre el resto se hace validación cruzada `StratifiedGroupKFold` de 5 folds, repetida 3
  veces (15 estimaciones pareadas), siguiendo el esquema de selección de modelos por validación
  cruzada de Murphy (2021).
- **Métrica principal: recall@10 %**, la fracción de los reingresos que cae en el 10 % de altas de
  mayor riesgo:
  - Traduce el coste del error a la capacidad del programa. Un falso negativo es un reingreso no
    atendido; un falso positivo ocupa una plaza que otro paciente necesitaba.
  - No obliga a fijar un cociente de costes que no se conoce.
  - Se reportan también k = 5 % y 20 %, PR-AUC, ROC-AUC y Brier.
- **Referencias de comparación (baselines).** Fijan el nivel mínimo que un modelo debe superar
  para justificar su uso:
  - **Regla de ingresos previos** (baseline principal): ordenar las altas por el número de
    hospitalizaciones del paciente en el año anterior (`number_inpatient`), de mayor a menor. No
    requiere modelo y cualquier hospital podría aplicarla.
  - **Orden aleatorio**: elegir el 10 % de las altas sin ningún criterio alcanza, en promedio, el
    10 % de los reingresos (recall@10 = 0,10). Es el valor que corresponde a no usar información y
    sirve para leer las demás cifras como mejora sobre ese mínimo.
- **Modelos.** Árbol de decisión, regresión logística L2, Random Forest e HistGradientBoosting:
  cuatro puntos del eje interpretabilidad–capacidad, con el mismo preprocesamiento.
- **Comparación.**
  - t-test de remuestreo corregido de Nadeau y Bengio (2003), porque los folds comparten datos y el
    t-test ingenuo subestima la varianza.
  - Corrección de Holm por comparaciones múltiples.
- **Ajuste.** Validación anidada: búsqueda aleatoria interna de 3 folds agrupados, con el mismo
  presupuesto (10 combinaciones) para todos los modelos.
- **Test.** IC 95 % por bootstrap de pacientes (B = 1000).

## 4. Resultados

**Validación cruzada (CP4).** Los cuatro modelos superan a la regla de ingresos previos en los 15
folds, pero por poco (recall@10 medio):
- regla de ingresos previos 0,206;
- árbol 0,217;
- logística 0,226;
- Random Forest 0,234;
- boosting 0,243.

La logística y el árbol no se distinguen entre sí, y tampoco el RF y la logística (p Holm = 0,13).

**Ajuste de hiperparámetros.** No cambia nada. Las diferencias *ajustado − por defecto* van de
−0,003 a +0,001, con IC centrados en 0. El límite está en la información de los datos, no en la
configuración de los modelos.

**Selección.** La regla fijada antes de ver el test dice: el modelo con mayor recall@10 anidado
(boosting, 0,242), salvo que uno más simple no se distinga de él. La logística no se distinguía
(p Holm = 0,39 con 5 folds externos), así que **se eligió la regresión logística**.

{{FIG:figuras/fig2_comparacion.svg|Figura 1. recall@10 de cada modelo: test con IC 95 % por bootstrap de pacientes (círculo y barra), validación cruzada 5×3 con hiperparámetros por defecto (triángulo) y validación anidada con ajuste (cuadrado). La línea punteada marca el orden aleatorio (0,10).}}

| Test (19 773 altas) | recall@10 [IC 95 %] | ROC-AUC | Brier | Diferencia vs. regla [IC 95 %] |
|---|---|---|---|---|
| Regla de ingresos previos | 0,217 [0,200, 0,237] | 0,611 | — | — |
| Árbol | 0,222 [0,203, 0,240] | 0,657 | 0,097 | +0,005 [−0,007, +0,017] |
| **Regresión logística (elegido)** | **0,228 [0,209, 0,244]** | 0,671 | 0,096 | +0,010 [−0,003, +0,023] |
| Random Forest | 0,247 [0,228, 0,268] | 0,679 | 0,095 | +0,030 [+0,018, +0,043] |
| Gradient boosting | 0,253 [0,234, 0,270] | 0,678 | 0,095 | +0,035 [+0,021, +0,050] |

En test, todos los valores de validación caen dentro de los IC: no hay sobreajuste al desarrollo.
Sin embargo, **el modelo elegido no supera con claridad a la regla** (+1,0 punto, IC que incluye el
0). Los ensambles sí la superan (+3,0 y +3,5) y también superan a la logística (+2,1 y +2,6 puntos,
IC por encima de 0).

La selección no se rehace a la vista del test, porque eso invalidaría su estimación. El resultado
del procedimiento es recall@10 = 0,228. El contraste se explica por la baja potencia de la regla
de selección (5 folds y 14 comparaciones con Holm). La CV de 15 folds de la CP4 ya mostraba al
boosting por encima de la logística (p Holm = 0,02), y el test apunta en la misma dirección.

{{FIG:figuras/fig1_recall_k.svg|Figura 2. Fracción de reingresos alcanzados en test según la capacidad del programa (k). La ventaja de los modelos sobre la regla es estable para todo k; los ensambles quedan por encima de la logística y el árbol.}}

En términos operativos, con capacidad para el 10 % de las altas:
- con la regla, 25 de cada 100 pacientes seguidos habrían reingresado;
- con la logística, 26;
- con el boosting, 29.

Sobre unos 2 244 reingresos, el boosting alcanza unos 80 reingresos más que la regla.

## 5. Límites

- **Calibración.** La logística está bien calibrada: en todos los deciles la diferencia es como
  mucho de 1,4 puntos (Figura 3). El Random Forest subestima el decil de mayor riesgo (0,245
  predicho frente a 0,280 observado). Si se comunica una probabilidad, la logística es la opción
  fiable.
- **Subgrupos** (logística, umbral global):
  - En **mayores de 80 años** el modelo apenas discrimina (ROC-AUC 0,58, recall 0,19), aunque es el
    grupo con más reingresos (12,2 %).
  - Por sexo y por raza registrada, las diferencias son pequeñas.
  - Con raza no registrada, el recall es muy bajo (0,06), pero el grupo es pequeño (447
    encuentros), así que la estimación es incierta.
- **Sensibilidad.** Evaluando solo el primer encuentro registrado de cada paciente (donde solo el
  11,5 % tiene ingresos previos, frente al 84 % en los encuentros posteriores), la regla cae a
  0,175, mientras que la logística sube a 0,242 y el boosting a 0,261. **La ventaja del modelo es
  mayor donde el historial de ingresos es escaso.**
- **Validez externa.** Los datos son de 1999–2008, de hospitales de EE. UU. elegidos sin
  aleatorización y sin fechas, así que no es posible una validación temporal.
- **Ruido en la etiqueta.** Los reingresos en otros hospitales no se observan y cuentan como
  negativos.
- **Causalidad.** El modelo predice riesgo, no el efecto de una intervención.

{{FIG:figuras/fig3_calibracion.svg|Figura 3. Calibración en test por deciles de probabilidad predicha. La diagonal es la calibración perfecta.}}

## 6. Ciclo de vida

Se simularon sobre el test tres cambios de registro plausibles. Los valores son de recall@10. El
PSI (índice de estabilidad poblacional) mide cuánto se aleja la distribución de las puntuaciones de
la observada en entrenamiento; por encima de 0,25 se considera una alerta.

| Cambio | logística | boosting | PSI (logística) |
|---|---|---|---|
| Sin cambios | 0,228 | 0,253 | 0,001 |
| Especialidad no registrada | 0,227 | 0,251 | 0,016 |
| Diagnósticos sin mapear (paso a ICD-10) | 0,225 | 0,240 | 0,012 |
| Sin historial de visitas | 0,176 | 0,192 | 0,374 |

- **Pérdida del historial:** la regla de ingresos previos se queda sin información y baja a 0,10,
  el nivel del orden aleatorio; los modelos pierden entre 5 y 6,5 puntos. El PSI supera el umbral
  de 0,25, así que el fallo se detectaría.
- **Paso a ICD-10:** degrada el boosting (−1,3 puntos) y el árbol (−2,1) **sin mover el PSI**. Es
  una degradación silenciosa.

**Plan de monitorización.** Si el modelo se pusiera en uso, se vigilaría de esta forma:
1. **Datos de entrada, en cada carga:** comparar con el entrenamiento la proporción de diagnósticos
   clasificados como "Other" y de especialidades sin registrar. Un aumento brusco señala un cambio
   de codificación, como el paso a ICD-10, que el PSI no detecta.
2. **Puntuación, cada mes:** calcular el PSI y revisar el modelo si supera 0,25.
3. **Rendimiento real, cada mes:** el reingreso solo se conoce 30 días después del alta. Con ese
   retraso se mide el recall@10 del modelo y de la regla de ingresos previos; si el modelo deja de
   superar a la regla, se retira y se vuelve a usar la regla.
4. **Recalibración y reentrenamiento:** si cambia la tasa de reingreso se reajustan las
   probabilidades; ante cambios de codificación o de tratamientos, se reentrena con datos recientes.

Además, un modelo entrenado con datos de 1999–2008 no debería usarse hoy sin
reentrenarlo: los diagnósticos actuales se codifican en ICD-10, no en ICD-9, y existen fármacos
para la diabetes que no figuran en los datos.

## 7. Conclusiones

- Con las variables disponibles, el reingreso a 30 días tiene un **techo predictivo bajo**
  (ROC-AUC ≈ 0,67). Ni el ajuste de hiperparámetros ni modelos más complejos lo mueven de forma
  apreciable.
- **P1.** Solo los ensambles superan a la regla de ingresos previos de forma concluyente en test, y
  por unos 3 puntos de recall@10. Su ventaja es mayor en los pacientes con poco historial de
  ingresos.
- **P2.** La elección no la decide la métrica sola:
  - Si el ranking lo usa personal clínico que necesita justificar cada caso, la regresión logística
    es interpretable y está bien calibrada, pero su ventaja sobre la regla no queda demostrada. En
    ese caso, la propia regla es una alternativa igual de defendible y más simple.
  - Si importa sobre todo alcanzar más reingresos, el boosting alcanza unos 80 reingresos más por
    cada 2 200 reingresos, a costa de explicabilidad y de una vigilancia más estricta frente a los
    cambios de codificación.
- La ventaja de los ensambles sobre la logística se observó en el test, que no debe usarse para
  seleccionar. Confirmarla requiere una muestra nueva.

**Referencias.**
- Strack, B. et al. (2014). *Impact of HbA1c Measurement on Hospital Readmission Rates*. BioMed
  Research International, 781670.
- Nadeau, C. y Bengio, Y. (2003). *Inference for the Generalization Error*. Machine Learning, 52,
  239–281.
- Murphy, K. P. (2021). *Probabilistic Machine Learning: An Introduction*. MIT Press.
