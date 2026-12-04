# CP5 — Ajuste, límites y ciclo de vida

*Angélica María Martínez Céspedez · Proyecto 2 — Estudio experimental. Tema: reingreso hospitalario en menos de 30 días en pacientes diabéticos. Datos: Diabetes 130-US Hospitals for Years 1999–2008 (UCI Machine Learning Repository).*

Reproducir: `python -m readmision.cli tune`, `... final` y `... figures`. Resultados en `outputs/ajuste/`, `outputs/final/` y `docs/figuras/`.

---

## 1. Ajuste de hiperparámetros dentro de la validación

### Protocolo

- **Validación anidada.** El bucle externo usa los mismos 5 folds agrupados por paciente que la
  repetición 0 de la CP4. En cada fold externo, el bucle interno (3 folds agrupados por paciente,
  solo con el train de ese fold) elige los hiperparámetros. El fold externo nunca interviene en la
  elección, así que su puntuación estima el rendimiento del *procedimiento completo*
  (buscar + entrenar), no de una configuración escogida a posteriori.
- **Presupuesto fijo e igual para todos:** búsqueda aleatoria de 10 combinaciones por modelo.
  Ningún modelo gana por haber explorado más.
- **Criterio interno:** recall@10, la misma métrica principal.
- **Espacios de búsqueda:**
  - árbol: profundidad, tamaño mínimo de hoja y criterio;
  - regresión logística: regularización C y umbral de agrupación de categorías raras;
  - Random Forest: profundidad, tamaño de hoja, fracción de variables y número de árboles;
  - boosting: tasa de aprendizaje, iteraciones, hojas, tamaño de hoja y regularización L2.
- Como los folds externos coinciden con los de la CP4, la comparación *ajustado − por defecto* es
  pareada fold a fold.

### Resultados

| Modelo | recall@10 externo (anidada) | Mejor puntuación interna | ROC-AUC | Ajustado − por defecto | IC 95 % |
|---|---|---|---|---|---|
| árbol | 0,216 ± 0,009 | 0,219 | 0,646 | +0,000 | [−0,008, +0,009] |
| reg. logística | 0,226 ± 0,011 | 0,226 | 0,661 | +0,000 | [−0,007, +0,007] |
| Random Forest | 0,234 ± 0,011 | 0,234 | 0,670 | −0,003 | [−0,012, +0,006] |
| boosting | 0,242 ± 0,012 | 0,237 | 0,671 | +0,001 | [−0,005, +0,008] |

**Lectura.**

- **El ajuste no mejora ningún modelo:** las diferencias frente a los hiperparámetros por defecto
  están entre −0,003 y +0,001, con intervalos centrados en 0.
- La puntuación interna (la mejor de la búsqueda) y la externa son casi iguales. Por tanto, el
  sesgo optimista de seleccionar entre 10 combinaciones es pequeño aquí.
- La conclusión es que el límite del rendimiento está en la información que contienen los datos,
  no en la configuración de los modelos.
- Los hiperparámetros finales (búsqueda repetida sobre todo el train) están en
  `outputs/ajuste/parametros_finales.json`.

## 2. Selección del modelo

**Regla fijada antes de mirar el test:** elegir el modelo con mayor recall@10 en la validación
anidada. Si un modelo más simple no se distingue de él (p de Holm > 0,05), se elige el más simple.
El orden de simplicidad es árbol < logística < RF < boosting.

- El mayor recall@10 anidado es el del **boosting** (0,242).
- **Boosting frente a árbol:** diferencia significativa (p Holm = 0,030).
- **Boosting frente a logística:** +0,016, IC [+0,000, +0,032], p Holm = 0,39. No se distinguen.

**Modelo elegido: regresión logística.**

**Advertencia sobre la potencia.** Con solo 5 folds externos y Holm aplicado sobre 14
comparaciones, la prueba tiene poca potencia. En la CP4, con 15 folds, el boosting sí superaba a
la logística (p Holm = 0,02). La regla favorece la simplicidad cuando la evidencia es escasa: es una
elección deliberada, y sus consecuencias se ven en el test (sección 3).

## 3. Evaluación única en el test reservado

Test: 19 773 encuentros de 13 998 pacientes que no aparecen en train; prevalencia del 11,35 %.
Los IC 95 % se obtienen por **bootstrap de pacientes** (B = 1000), que respeta la dependencia entre
encuentros del mismo paciente. Las diferencias son pareadas (misma remuestra).

| Modelo | recall@10 [IC 95 %] | precision@10 | ROC-AUC [IC 95 %] | Brier | Dif. vs. regla [IC 95 %] | Dif. vs. logística [IC 95 %] |
|---|---|---|---|---|---|---|
| Orden aleatorio | 0,100 | 0,113 | 0,500 | — | −0,117 | −0,126 |
| Regla de ingresos previos | 0,217 [0,200, 0,237] | 0,247 | 0,611 [0,597, 0,627] | — | — | −0,010 [−0,023, +0,003] |
| árbol | 0,222 [0,203, 0,240] | 0,252 | 0,657 [0,642, 0,670] | 0,097 | +0,005 [−0,007, +0,017] | −0,005 [−0,018, +0,008] |
| **reg. logística (elegido)** | **0,228 [0,209, 0,244]** | 0,258 | 0,671 [0,658, 0,684] | 0,096 | +0,010 [−0,003, +0,023] | — |
| Random Forest | 0,247 [0,228, 0,268] | 0,280 | 0,679 [0,666, 0,693] | 0,095 | **+0,030 [+0,018, +0,043]** | **+0,021 [+0,008, +0,034]** |
| boosting | 0,253 [0,234, 0,270] | 0,287 | 0,678 [0,666, 0,691] | 0,095 | **+0,035 [+0,021, +0,050]** | **+0,026 [+0,014, +0,038]** |

**Lectura.**

- El rendimiento en test es coherente con la validación (todas las cifras de CV caen dentro de los
  IC de test). No hay señales de sobreajuste al conjunto de desarrollo.
- **El modelo elegido no supera con claridad a la regla simple en test:** +1,0 punto, con un IC que
  incluye el 0. Random Forest y boosting sí la superan, en +3,0 y +3,5 puntos, y también superan a
  la logística, en +2,1 y +2,6 puntos.
- No se cambia la selección a la vista del test: hacerlo convertiría el test en otro conjunto de
  validación, y su estimación dejaría de ser insesgada. El rendimiento que se reporta como resultado
  del procedimiento es el de la logística: **recall@10 = 0,228**.
- Lo que sí puede afirmarse es que la evidencia, tanto la CV de 15 folds de la CP4 como el test,
  apunta en la misma dirección: los ensambles rinden unos 2–3 puntos más que la logística. Para
  confirmar esa ventaja sin sesgo haría falta una muestra nueva.

**Interpretación operativa.** Con capacidad para el 10 % de las altas, el programa recibiría unos
1 977 pacientes por cada 19 773 altas:
- Con la regla, 25 de cada 100 seleccionados reingresan.
- Con la logística, 26 de cada 100.
- Con el boosting, 29 de cada 100.

Para los ~2 244 reingresos de ese periodo, la diferencia entre la regla y el boosting equivale a
unos 80 reingresos adicionales alcanzados.

## 4. Límites del modelo

### Calibración

La logística está bien calibrada: en todos los deciles, la diferencia entre la probabilidad media
predicha y la tasa observada es como mucho de 1,4 puntos. Random Forest **subestima** el riesgo del
decil más alto (predice 0,245 y se observa 0,280). Si se comunicara una "probabilidad de
reingreso", la logística sería la más fiable. Si solo se usa el orden del ranking, la calibración
no afecta a recall@k.

### Rendimiento por subgrupos (logística, umbral global del top-10 %)

| Grupo | n | Prevalencia | % marcados | recall | ROC-AUC |
|---|---|---|---|---|---|
| Edad < 50 | 3 198 | 10,6 % | 8,2 % | 0,232 | 0,721 |
| Edad 50–69 | 7 823 | 11,3 % | 8,9 % | 0,252 | 0,692 |
| Edad 70–79 | 4 921 | 11,3 % | 11,0 % | 0,216 | 0,666 |
| **Edad ≥ 80** | 3 831 | 12,2 % | 12,4 % | **0,193** | **0,581** |
| Mujer / Hombre | 10 726 / 9 047 | 11,4 / 11,2 % | 10,1 / 9,8 % | 0,232 / 0,222 | 0,675 / 0,667 |
| Afroamericano / Caucásico | 3 697 / 14 813 | 10,8 / 11,7 % | 10,5 / 10,2 % | 0,218 / 0,234 | 0,674 / 0,668 |
| Raza no registrada | 447 | 7,2 % | 4,5 % | 0,062 | 0,669 |

- **Mayores de 80 años:** el modelo apenas discrimina (ROC-AUC 0,58). Es el grupo con más
  reingresos y el peor servido. Plausiblemente, en esa edad el reingreso depende más de factores no
  registrados (fragilidad, apoyo social).
- **Sexo y raza registrada:** diferencias pequeñas, dentro de lo esperable por variabilidad.
- **Raza no registrada:** recall muy bajo (0,06). El grupo es pequeño (447 encuentros, ~32
  reingresos), así que la estimación es muy incierta. Coincide con lo visto en la CP3: la ausencia
  de raza se asocia con menor riesgo, y el modelo lo aprendió.

### Sensibilidad: un encuentro por paciente

Si se evalúa solo el primer encuentro registrado de cada paciente en test (13 998), la regla de
ingresos previos cae a recall@10 = 0,175 (ROC-AUC 0,546). La causa es que en esos encuentros solo
el 11,5 % de los pacientes tiene hospitalizaciones en el año anterior, frente al 84 % en los
encuentros posteriores. Los modelos se mantienen: logística 0,242, boosting 0,261. **La ventaja
del modelo sobre la regla es mayor donde el historial de ingresos es escaso**, que es justo donde
la regla tiene menos información.

## 5. Ciclo de vida: qué le pasaría al modelo con el tiempo

### Fuentes de deriva previsibles

| Tipo | Ejemplo en este dominio | Efecto esperado |
|---|---|---|
| Cambio en la codificación | ICD-9 → ICD-10 (EE. UU., 2015): los grupos diagnósticos dejan de mapearse | Las variables de diagnóstico pierden su significado |
| Cambio en el registro | Un hospital deja de registrar la especialidad o el historial de visitas | Pérdida de información de entrada |
| Cambio clínico (*concept drift*) | Fármacos nuevos (p. ej. iSGLT2, aGLP-1) que no existen como columnas; protocolos de alta que reducen reingresos | La relación entre variables y reingreso cambia; la prevalencia baja |
| Cambio de población | Más pacientes ≥ 80 años | Peor rendimiento medio (ver subgrupos) |

### Simulación de cambios de registro sobre el test

| Escenario | regla | árbol | logística | RF | boosting | PSI de la puntuación (logística) |
|---|---|---|---|---|---|---|
| Sin cambios | 0,217 | 0,222 | 0,228 | 0,247 | 0,253 | 0,001 |
| Especialidad no registrada | 0,217 | 0,222 | 0,227 | 0,245 | 0,251 | 0,016 |
| Diagnósticos sin mapear (ICD-10) | 0,217 | **0,201** | 0,225 | 0,247 | 0,240 | 0,012 |
| Sin historial de visitas | **0,100** | 0,157 | 0,176 | 0,190 | 0,192 | **0,374** |

(recall@10. El PSI, índice de estabilidad poblacional, mide cuánto se aleja la distribución de las
puntuaciones de la observada en entrenamiento: por debajo de 0,10 se considera estable y por encima
de 0,25, un cambio que requiere revisión.)

**Lectura.**

- **Pérdida del historial:** es el fallo más grave. La regla de ingresos previos se queda sin
  información (todas las altas empatan) y baja a 0,10, el nivel del orden aleatorio; los modelos
  pierden entre 5 y 6,5 puntos. El PSI (0,29–1,37 según el modelo) supera con holgura el umbral habitual de
  alarma de 0,25: este fallo **se detectaría** vigilando solo las entradas.
- **Fallo de mapeo de diagnósticos:** el árbol pierde 2,1 puntos y el boosting 1,3, pero el PSI no
  pasa de 0,05. Es una **degradación silenciosa**: no se detecta mirando la distribución de la
  puntuación.
- **Robustez relativa:** la logística y el Random Forest son los más estables. Promedian muchas
  variables, así que perder un bloque les afecta menos que a un árbol que depende de pocos cortes.

### Plan de monitorización

Si el modelo se pusiera en uso, se vigilaría en cinco niveles:

1. **Datos de entrada, en cada carga:** comparar con el entrenamiento la proporción de cada
   categoría, en particular la de diagnósticos clasificados como "Other" y la de especialidades sin
   registrar. Un aumento brusco señala un cambio de codificación, como el paso a ICD-10, que no se
   detecta mirando solo la puntuación (es la degradación silenciosa descrita arriba).
2. **Puntuación y variables de historial, cada mes:** calcular el PSI y revisar el modelo si supera
   0,25.
3. **Rendimiento real, cada mes:** si un paciente reingresa o no solo se sabe 30 días después del
   alta. Con ese retraso se calcula el recall@10 del modelo y el de la regla de ingresos previos
   sobre las altas ya cerradas. Si el modelo deja de superar a la regla, se retira y se vuelve a
   usar la regla.
4. **Recalibración:** si cambia la tasa de reingreso (por ejemplo, por nuevos protocolos de alta),
   se reajustan las probabilidades para que sigan coincidiendo con la tasa observada. Solo es
   necesario si las probabilidades se comunican como tales.
5. **Reentrenamiento:** ante cambios de codificación o de tratamientos, el modelo se vuelve a
   entrenar con datos recientes.

Además, un modelo entrenado con datos de 1999–2008 **no debería usarse hoy sin
reentrenarlo**: los diagnósticos actuales se codifican en ICD-10, no en ICD-9, y existen fármacos
para la diabetes (iSGLT2, aGLP-1) que no figuran en los datos.

## 6. Qué permite y qué no permite concluir

**Permite:**

- Con estas variables, predecir el reingreso < 30 días tiene un techo bajo: ROC-AUC ≈ 0,67 y
  recall@10 ≈ 0,23–0,25. Ningún modelo ni ajuste lo mueve de forma apreciable.
- Los ensambles (RF, boosting) superan a la regla de ingresos previos por unos 3 puntos de
  recall@10 en test. La logística y el árbol no la superan de forma concluyente.
- La ventaja de los modelos es mayor en los pacientes con poco historial de ingresos.

**No permite:**

- Afirmar rendimiento en el presente o en otros hospitales (datos de 1999–2008 de EE. UU., sin
  validación temporal).
- Afirmar que el seguimiento evitaría reingresos: el estudio predice riesgo, no estima el efecto de
  una intervención.
- Afirmar que la ventaja de los ensambles sobre la logística es definitiva: la observación procede
  del test, que no debe usarse para seleccionar. Confirmarla requiere datos nuevos.
