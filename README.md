# Project: School Calendar and Air Quality in the Monterrey Metropolitan Area — Article Analysis

Summary
-------
*[Placeholder — to be written from the final version of the article once the manuscript is closed.]*

Data
----
All air-quality measurements originate from **SIMA** (Sistema Integral de Monitoreo Ambiental), the official hourly monitoring network of the Monterrey Metropolitan Area, Nuevo León, Mexico (period 2023-01 to 2025-06, fifteen physical stations grouped into six monitoring zones, five pollutants).

- Raw data folder: `data_raw/` — the three original SIMA Excel workbooks, exactly as delivered. Notebook 00 starts from these.
- Primary processed data folder: `data_processed/`
- Files built by notebook 00 (raw pipeline):
  - `data_processed/base_horaria_zonas.csv.gz` — hourly series consolidated by zone straight from the raw workbooks (reproduces the inherited combined dataset with correlation 1.0000)
  - `data_processed/calendario_oficial_sep.csv` — official SEP school calendar (verified term dates, vacation blocks, suspension days, and the four-category day type)
  - `data_processed/censo_datos/tabla_datos_perdidos.csv` and `zonas_y_estaciones_fisicas.csv` — missing-data table and the physical-station → zone mapping
- Inherited input files (the pre-processed datasets this analysis started from; notebook 00 shows they derive exactly from `data_raw/`):
  - `data_processed/datos_sima_limpios_combined.csv` — combined hourly dataset (pre-imputation; note: contains duplicated keys from overlapping source files, quantified in notebooks 00 and 02)
  - `data_processed/datos_aggregados_dia_estacion_franja.csv` — raw hourly values for the morning peak frame
  - `data_processed/datos_aggregados_dia_estacion_franja_imputado.csv` — day/station/frame aggregate, hybrid imputation
  - `data_processed/datos_aggregados_dia_estacion_franja_MIMA.csv` — same aggregate, MIMA imputation
  - `data_processed/datos_sima_imputados.csv.gz` / `datos_sima_imputados_MIMA.csv.gz` — hourly imputed series (hybrid / MIMA), used by notebook 10
- Files built by notebook 01 (used by every later notebook):
  - `data_processed/panel_pico_hibrido.csv`, `panel_pico_MIMA.csv` — day-station analysis panels with the official calendar
  - `data_processed/gaps_franjas_hibrido.csv`, `gaps_franjas_MIMA.csv` — peak vs off-peak log-gaps
  - `data_processed/inicios_bloques_clase.csv`, `cortes_placebo.csv` — student-return dates and placebo cut dates
  - `data_processed/calendario_limpio_mayoritario.csv` — the data-derived majority calendar, kept only as a diagnostic (65.9% agreement with the official one)
- MIMA artifacts: `data_processed/mima/` (trained model `mima_pato_model.pt`, audit metrics, training scripts)

Notebooks
---------
- `Models/00_datos_desde_cero.ipynb`: full pipeline from the raw SIMA Excel workbooks — parsing both workbook layouts, the physical-station → zone consolidation (with verification against the inherited dataset), the missing-data table, the recipe for imputing a new dataset, and the construction of the official SEP school calendar from verified sources.
- `Models/01_calendario_y_franjas.ipynb`: applies the official SEP calendar to build the analysis panels and peak/off-peak gaps; defines student-return and placebo cut dates; quantifies (as a diagnostic) how much the inconsistent `clase` column and the data-derived majority calendar disagree with the official one.
- `Models/02_censo_datos.ipynb`: data census — duplicated-row diagnosis and robustness, hourly coverage per station/pollutant/month, fully-imputed cells in the peak frame, and day counts per season × school regime (balance checks).
- `Models/03_analisis_estacional.ipynb`: season-stratified analysis — monthly seasonal pattern by regime, class-vs-vacation contrasts inside each season (with month fixed effects), season-vs-regime magnitude comparison, and the frame design by season.
- `Models/04_auditoria_MIMA.ipynb`: MIMA audit (artificial-gap metrics, physics/chemistry checks) and hybrid-vs-MIMA aggregate comparison.
- `Models/05_did_franjas.ipynb`: frame double-difference (peak 7-9 vs off-peak 10-12), weekday/weekend triple difference, placebos.
- `Models/06_sur_conjunto.ipynb`: joint SUR with cluster-robust Wald tests; crude vs original-report vs preferred specification; PC1; placebos and leave-one-station-out; validated against statsmodels.
- `Models/07_manova_permanova.ipynb`: Pillai MANOVA replication plus PERMANOVA with restricted (circular-shift) permutation.
- `Models/08_its_rdit.ipynb`: interrupted time series (ARMA errors by AIC), per-cut jumps, RDiT with donut and placebo cuts, GEE AR(1) as backup method.
- `Models/09_inferencia_fina.ipynb`: wild cluster bootstrap, TOST equivalence tests, 95% upper bounds, Romano-Wolf correction.
- `Models/10_perfil_horario.ipynb`: full diurnal profiles (school vs vacation weekdays), the hour-by-hour class coefficient with controls (off-mechanism hours as placebo windows), station-level heterogeneity of the frame DiD, and PM levels vs WHO 2021 annual guidelines.

Methods and Techniques
----------------------
- Reproducible raw-data pipeline: physical-station → zone consolidation verified against the inherited dataset.
- Official SEP school calendar (term dates verified against public sources) with a four-category day type (weekday/weekend × school/vacation); the data-derived majority calendar kept as a diagnostic.
- Data census: duplicate quantification, coverage grids, missing-data table, imputation balance across season × regime.
- Identification battery: within-day frame double-differences (equivalent to date×station fixed effects), joint SUR with weekly cluster-robust inference, restricted-permutation PERMANOVA, ITS, RDiT, GEE.
- Season-stratified contrasts with month fixed effects inside each stratum.
- Publication-grade inference: null-imposed Rademacher wild cluster bootstrap (B = 999), TOST equivalence tests, one-sided 95% upper bounds, Romano-Wolf stepdown correction.
- Every analysis is run twice (hybrid and MIMA imputations).

Key Findings and Conclusions
---------------------------
*[Placeholder — to be completed with the article's final results and conclusions.]*

How to Run
----------
Python 3.11 with pandas, numpy, matplotlib, seaborn, scipy, statsmodels (plus `python-calamine` to read the raw Excel workbooks in notebook 00, and torch only to retrain MIMA). Run the notebooks in numeric order; 00 rebuilds everything from the raw workbooks and 01 builds the panels every later notebook uses. Runtime is a few minutes per notebook (09 runs 4 bootstrap blocks of 999 replications).

Credits
-------
- **Air-quality data:** SIMA — Sistema Integral de Monitoreo Ambiental de la Zona Metropolitana de Monterrey (Gobierno del Estado de Nuevo León), the official monitoring network that measures the city's air.
- **MIMA imputation model (MIMA-v1):** Emilio Gómez, Marcelo Sánchez, Jesús Medina, Luis Montibeller, and Santiago Pérez (Tecnológico de Monterrey), developed for MA2003B under professors Raúl Gómez Muñoz and Blanca Rosa Ruiz Hernández. Repository: `sntsemilio/MA2003B-Equipo-6-MIMA-v6`, cited as required by its license. The associated COMIA article and final course report are cited in the manuscript's bibliography.
