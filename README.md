# ARTIC: Assessment of Respiratory and Thermal Impact from Cold

Open-source multi-scale probabilistic forecasting framework for cold- and respiratory-related excess mortality across sub-national districts, provinces, states, and sovereign nations.

*(Originally developed under the Portuguese acronym Alerta de Risco Termico e Impacto Climatico; aligned in international English as **ARTIC: Assessment of Respiratory and Thermal Impact from Cold**, paired with **PYRA: Predictive Yield and Risk Assessment for Heat**.)*

## Methodological Architecture

ARTIC implements a canonical two-stage epidemiological forecasting model driven exclusively by openly accessible, continuously updated public surveillance and meteorological repositories:

1. **Multi-Decade Open Data Integration (`2000 - 2026`):**
   - **Mortality Surveillance (Weekly):** Eurostat (`demo_r_mwk3_t` 746 NUTS-3 districts, `demo_r_mwk2_ts` 206 NUTS-2 provinces, `demo_r_mwk_05` national and age-stratified `>= 65y` / `>= 85y`, `2000 - 2026`), Statistics Canada (`13-10-0768-01` national and 10 provinces, `2010 - 2026`), US CDC/NCHS (`3yf8-kanr` + `r8kw-7aab` 53 jurisdictions, `2014 - 2026`), and OECD SDMX (`2015 - 2026`).
   - **Population-Weighted Urban Meteorology:** GeoNames (`cities15000`) population-weighted urban exposure anchors (no geometric polygon centroids) fusing Meteostat WMO stations with NASA POWER MERRA-2 daily temperature and specific humidity (`QV2M`, `2000 - 2026`), live 51-member ECMWF IFS 14-day ensembles, and archived operational NOAA NCEP GFS-MEX 00 UTC runs (`D+1` to `D+8`) with rolling 30-day (`BC-30`) bias correction.
   - **Respiratory Pathogens & Official Demography:** Strictly causal respiratory surveillance from US CDC NHSN hospital admissions, ECDC ERVISS sentinel positivity, and WHO FluNet (`2000 - 2026`), combined with official pre-holdout (`2022`) resident population `% >= 65 years` from Eurostat (`demo_r_pjangrp3`), US Census Bureau, Statistics Canada (`17-10-0005-01`), and World Bank.
2. **Stage-1 Penalized Negative Binomial (NB2) Tensor-Product Cross-Basis DLNM:**
   - Mortality-derived empirical minimum mortality temperature (`MMT`) via 3-df natural cubic B-spline.
   - Canonical `2 x 3` daily tensor-product cold cross-basis (quadratic sub-MMT exposure centered at `MMT` x 3-df log-lag basis across `0 - 28` days) plus sub-MMT specific humidity deficit, 21-day cold-acclimatization shock, lagged respiratory pathogen circulation, and lagged vital-registration residual state (`3`-week publication delay).
3. **Stage-2 Cholesky REML Multivariate Meta-Regression (`mixmeta BLUP`):**
   - Positive-definite Cholesky-parameterized Restricted Maximum Likelihood (`REML`) estimation of between-region covariance conditioned on winter climatology, humidity, and official `% >= 65 years` population share, borrowing statistical strength across low-count `NUTS-3` districts.
4. **Proper Discrete Probabilistic Evaluation:**
   - Exact 96-point Laio-Tamea discrete NB2 CRPS, Weighted Interval Score (`WIS`) decomposition (dispersion + underprediction + overprediction), NB2 logarithmic score, nominal `50%` and `95%` asymmetric NB2 prediction intervals, randomized discrete PIT, and EuroMOMO `z >= 2.0` / `>= +15%` surge warning verification.

## Quick Start

```bash
# 1. Install package
pip install -e .

# 2. Sync 2000 - 2026 open data repositories, Census demography, and archived NOAA GFS-MEX NWP
python scripts/01_sync_open_data.py

# 3. Run full multi-scale rolling-origin validation, nested M0 - M4 benchmarks, LOCO, and sensitivities
python scripts/02_run_multiscale_validation.py

# 4. Export live 51-member ECMWF ensemble forecast plumes
python scripts/03_export_live_forecasts.py

# 5. Run automated unit and repository hygiene tests
pytest -q
```

## License and Author

Distributed under the MIT License (`LICENSE`).  
**Author:** João Rocha Gomes
