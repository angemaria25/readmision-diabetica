# Proyecto 2 — Reingreso hospitalario en pacientes diabéticos (Elementos de IA)

**Autora:** Angélica María Martínez Céspedez

Estudio experimental: ¿se puede predecir, en el momento del alta, si un paciente diabético
reingresará en **menos de 30 días**? Datos: *Diabetes 130-US Hospitals 1999–2008* (UCI, ver
[`data/README.md`](data/README.md)).

## Estado por entregas

| Entrega | Contenido | Estado |
|---|---|---|
| CP3 — Preparación de datos | diagnóstico, faltantes, atípicos, pipeline sin fuga | listo: [`docs/cp3_preparacion_datos.md`](docs/cp3_preparacion_datos.md), comandos `diagnose`, `prepare`, `fuga` |
| CP4 — Diseño experimental | preguntas, baseline, partición, métrica y costo del error | listo: [`docs/cp4_diseno_experimental.md`](docs/cp4_diseno_experimental.md), comando `cv` |
| CP5 — Ajuste, límites, ciclo de vida | HPO dentro de la CV, comparación con variabilidad, deriva | listo: [`docs/cp5_ajuste_limites_ciclo_vida.md`](docs/cp5_ajuste_limites_ciclo_vida.md), comandos `tune`, `final` |
| Final | informe (≤ 5 pág.) + este repositorio | listo: [`docs/informe.pdf`](docs/informe.pdf) (fuente: `docs/informe.md`) |

## Estructura

```
readmision-diabetica/
├── data/                 # CSV originales (con SHA-256 verificado al cargar)
├── docs/                 # entregas CP3–CP5, informe (md/html/pdf), figuras y build_informe.py
├── notebooks/            # exploración; llaman al código de src/, no lo duplican
├── outputs/              # todo lo generado por el código (se puede borrar y regenerar)
│   ├── diagnostico/      # tablas de calidad de datos + resumen.md
│   ├── splits/           # pacientes de test congelados + resumen de la partición
│   ├── fuga/             # experimento: efecto de distintas fugas en la validación
│   ├── cv/               # métricas por fold, resumen y comparaciones pareadas
│   ├── ajuste/           # validación anidada e hiperparámetros finales
│   ├── final/            # evaluación en test, calibración, subgrupos, robustez
│   └── modelos/          # modelos entrenados (.joblib, no se versionan)
├── src/readmision/
│   ├── config.py         # rutas, SEMILLA, constantes del dominio
│   ├── data.py           # carga correcta ('?' = faltante, 'None' = no medido)
│   ├── preprocessing.py  # reglas fijas (clean) + pipeline sklearn aprendido
│   ├── splits.py         # particiones agrupadas por paciente
│   ├── diagnostics.py    # diagnóstico de calidad
│   ├── metrics.py        # recall@k (métrica principal) y secundarias
│   ├── models.py         # 2 baselines + 4 modelos (árbol, logística, RF, boosting)
│   ├── evaluation.py     # CV repetida + t-test corregido de Nadeau–Bengio + Holm
│   ├── leakage.py        # experimento de fuga (CP3)
│   ├── tuning.py         # ajuste de hiperparámetros con validación anidada (CP5)
│   ├── final.py          # selección, test, calibración, subgrupos, deriva (CP5)
│   ├── figures.py        # figuras del informe
│   └── cli.py            # punto de entrada
├── pyproject.toml
└── requirements.txt      # versiones fijadas
```

## Cómo reproducir desde cero

Requisitos: Python 3.12 (probado con 3.12.9).

```powershell
git clone https://github.com/angemaria25/readmision-diabetica.git
cd readmision-diabetica
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pip install -e .
python -m readmision.cli all
```

`all` ejecuta, en orden:

| Comando | Qué hace | Salida |
|---|---|---|
| `diagnose` | diagnóstico de calidad, faltantes, ruido y atípicos | `outputs/diagnostico/` |
| `prepare` | congela la partición de test por paciente y verifica que no haya pacientes compartidos entre train/test ni entre folds | `outputs/splits/` |
| `fuga` | compara la validación correcta con dos formas de fuga | `outputs/fuga/` |
| `cv` | validación cruzada 5×3 de los 2 baselines y los 4 modelos | `outputs/cv/` |
| `tune` | ajuste de hiperparámetros con validación anidada y modelos finales | `outputs/ajuste/`, `outputs/modelos/` |
| `final` | selección del modelo y evaluación única en test | `outputs/final/` |
| `figures` | figuras del informe | `docs/figuras/` |

Cada comando puede ejecutarse por separado (`python -m readmision.cli cv`). Para regenerar el
informe (HTML y, si hay Edge o Chrome instalado, PDF): `python docs/build_informe.py`. Con la semilla fija (`config.SEED = 42`) la
partición es idéntica en cada ejecución.

## Decisiones de preparación (resumen; justificación en `docs/cp3_preparacion_datos.md`)

- **Población**: se excluyen altas por fallecimiento u hospicio (`discharge_disposition_id`
  ∈ {11, 13, 14, 19, 20, 21}): no pueden reingresar. Se excluyen 3 filas con sexo inválido.
- **Objetivo**: `readmitted == "<30"` → 1; `">30"` y `"NO"` → 0 (prevalencia ≈ 11,4 %).
- **Fuga por paciente**: el 23,5 % de los pacientes tiene varios encuentros; toda partición
  (test y CV) se agrupa por `patient_nbr`.
- **Faltantes**: `weight` (97 %) se elimina; `payer_code`, `medical_specialty` y `race`
  conservan el faltante como categoría propia; `A1Cresult`/`max_glu_serum = None` es
  "no medido" y se mantiene como categoría; los códigos NULL/Not Mapped de los IDs
  administrativos se unifican en "Desconocido".
- **Atípicos**: se conservan (son pacientes de alta utilización, con más reingresos);
  `log1p` sobre los tres conteos de visitas.
- **Lo aprendido de los datos** (escalado, agrupación de categorías raras con
  `min_frequency`) está dentro del `Pipeline` y se ajusta solo con el train de cada fold.
