# Datos

**Diabetes 130-US Hospitals for Years 1999–2008** — UCI Machine Learning Repository (id 296).
Licencia CC BY 4.0 (se permite redistribuir citando la fuente).

- Página: https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008
- Artículo: Strack, B. et al. (2014). *Impact of HbA1c Measurement on Hospital Readmission Rates:
  Analysis of 70,000 Clinical Database Patient Records*. BioMed Research International, 781670.

| Fichero | Contenido | SHA-256 |
|---|---|---|
| `diabetic_data.csv` | 101 766 encuentros × 50 columnas | `0689e7ec031237dc63031b938805c48377748761a3b26acab621567afa24df97` |
| `IDS_mapping.csv` | significado de `admission_type_id`, `discharge_disposition_id`, `admission_source_id` | `f1bb82b471cb34649352597572c9b1fb00bd27f77b9f5a22a03dc3eb1039749e` |

El código comprueba estos hashes al cargar (`readmision.data.verify_files`). Si se descargan
de nuevo desde UCI, basta con colocar ambos CSV en esta carpeta.

Codificación: faltante = `?`. En `max_glu_serum` y `A1Cresult`, `None` significa
*prueba no realizada* y **no** es un faltante (se lee con `keep_default_na=False`).
