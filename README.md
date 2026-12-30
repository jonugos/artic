# ARCTIC: Assessment of Respiratory, Climatic, and Thermal Impact from Cold

Open-source multi-scale probabilistic forecasting framework for cold- and respiratory-related excess mortality across sub-national districts, provinces, states, and sovereign nations.

*(Aligned in international English as **ARCTIC: Assessment of Respiratory, Climatic, and Thermal Impact from Cold**, paired with the sister heat-mortality framework **PYRA: Predictive Yield & Risk Assessment for Heat**.)*

## Frozen Evaluation Specification & Dual-Era Validation

All validation results for Paper 1 are anchored to the frozen model specification tagged **`spec-freeze-v1.0.0`** (commit `ca69248303f6fd5e15b310481955605d43167a9f`, tagged prior to aligning the acronym spelling from `ARTIC` to `ARCTIC` with zero algorithmic or numerical changes):

- **Untouched Pre-Pandemic Temporal Replication (`2016/17 - 2019/20`, `scripts/04_run_temporal_replication.py`):** Primary non-overlapping sub-national cohort `N = 1,027` (`964` EU NUTS-3 + `63` North America; `45` spatial clusters; `65,728` test cold unit-weeks) achieved **CRPSS = +14.96%** (cluster-bootstrap 95% CI `13.82 - 16.22`, `p = 0.0002`, `98.1%` positive, 95% PI coverage `95.1%`), with 39-country LOCO transfer **+19.13%** (`37/39` positive).
- **Post-Pandemic Development Hold-Out (`2023/24 - 2025/26`, `scripts/02_run_multiscale_validation.py`):** Primary non-overlapping sub-national cohort `N = 809` (`746` EU NUTS-3 + `63` North America; `43` clusters; `42,302` test cold unit-weeks) achieved **CRPSS = +9.18%** (`7.59 - 10.94`, `p = 0.0002`, `87.1%` positive, 95% PI coverage `95.9%`), with 39-country LOCO transfer **+14.15%** (`35/39` positive).
- **US Operational Weather-Information Ladder (`53` jurisdictions, `2,809` cold unit-weeks, Sunday 00 UTC NOAA GFS-MEX MOS):** Exact 8-column target-week substitution across Persistence (`+22.08%`, MAE `3.69 C`), Raw GFS-MEX (`+20.32%`, MAE `1.20 C`), Causal BC-30 GFS-MEX (`+21.56%`, MAE `1.02 C`; `+1.24 pp` vs Raw, `p = 0.0008`), and Observed Weather (`+21.35%`).

## Methodological Architecture

ARCTIC implements a canonical two-stage epidemiological forecasting model driven exclusively by openly accessible, continuously updated public surveillance and meteorological repositories:

1. **Multi-Decade Open Data Integration (`2000 - 2026`):**
   - **Mortality Surveillance (Weekly):** Eurostat (`demo_r_mwk3_t` NUTS-3 districts, `demo_r_mwk2_ts` NUTS-2 regions, `demo_r_mwk_05` national and age-stratified `>= 65y` / `>= 85y`, `2000 - 2026`), Statistics Canada (`13-10-0768-01`, `2010 - 2026`), US CDC/NCHS (`3yf8-kanr` + `r8kw-7aab` 53 jurisdictions, `2014 - 2026`), and OECD STMF (`2015 - 2026`).
   - **Population-Weighted Urban Meteorology:** GeoNames (`cities15000`) population-weighted urban exposure anchors fusing 1,356 Meteostat WMO stations with 990 NASA POWER MERRA-2 daily temperature and specific humidity (`QV2M`, `2000 - 2026`), live 51-member ECMWF IFS 14-day ensembles, and archived operational NOAA NCEP GFS-MEX 00 UTC MOS (`447,797` local-day rows across 53 US jurisdictions, leads `1 - 7`) with rolling 30-day (`BC-30`) causal bias correction.
   - **Respiratory Pathogens & Official Demography:** Strictly causal 1-week lagged respiratory surveillance from US CDC NHSN, ECDC ERVISS, and WHO FluNet (`2000 - 2026`), combined with official `2022` resident population `% >= 65 years` from Eurostat (`demo_r_pjangrp3`), US Census Bureau, Statistics Canada (`17-10-0005-01`), and World Bank.
2. **Stage-1 Penalized Negative Binomial (NB2) Tensor-Product Cross-Basis DLNM:**
   - Empirical minimum mortality temperature (`MMT`) via REML-penalized 3-df natural cubic B-spline across `P10 - P99` with boundary-hit tracking.
   - Canonical `2 x 3` daily tensor-product cold cross-basis (`0 - 28` days) plus orthogonalized specific-humidity deficit (`dry_qv`), 21-day cold-shock drop (`shock21`), 1-week lagged respiratory pathogen circulation, and 3-week lagged vital-registration residual state (`Delta_mort = 3` weeks).
3. **Stage-2 Cholesky REML Multivariate Meta-Regression (`mixmeta BLUP`):**
   - Positive-definite Cholesky-parameterized Restricted Maximum Likelihood (`REML`) estimation of between-region covariance conditioned on winter climatology, humidity, and official `% >= 65 years` population share, with leak-free inner-window tuning.
4. **Proper Discrete Probabilistic Evaluation:**
   - Exact 96-point discrete NB2 CRPS, Weighted Interval Score (`WIS` / `rWISS`) decomposition, NB2 logarithmic score, asymmetric `50%` and `95%` NB2 prediction intervals (both M4 and M0), external 5-year same-week NB2 naive climatology, discrete PIT, cluster-bootstrap 95% CIs, and Newey-West HAC Diebold-Mariano tests.

## Quick Start

```bash
# 1. Install package
pip install -e .

# 2. Sync 2000 - 2026 open data repositories, official demography, and archived NOAA GFS-MEX MOS
python scripts/01_sync_open_data.py

# 3. Run post-pandemic development hold-out validation, weather-information ladder, LOCO, and sensitivities
python scripts/02_run_multiscale_validation.py

# 4. Run untouched pre-pandemic temporal replication (2016/17 - 2019/20)
python scripts/04_run_temporal_replication.py

# 5. Export live 51-member ECMWF ensemble forecast plumes
python scripts/03_export_live_forecasts.py

# 6. Run automated unit and repository hygiene tests
pytest -q
```

## License and Author

Distributed under the MIT License (`LICENSE`).  
**Author:** João Rocha Gomes
