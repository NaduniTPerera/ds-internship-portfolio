# DS Internship Portfolio

Work from an 8-day data science internship. It starts with a NYC Taxi trip data warehouse.

## Project structure

```
data/
  raw/          # downloaded source data (not committed)
  processed/    # cleaned / transformed data (not committed)
docker/         # Docker / docker-compose files for the warehouse
notebooks/      # exploration and analysis notebooks
reports/
  figures/      # charts used in reports
sql/            # schema and query files
src/ds_intern/  # reusable Python code
tests/          # pytest tests
```

## Setup

Requirements: [uv](https://docs.astral.sh/uv/), Python 3.12, Docker Desktop.

```bash
# install dependencies into .venv
uv sync

# create your local config, then edit the values
cp .env.example .env

# run tests
uv run pytest
```

## Database (PostgreSQL 16 in Docker)

```bash
# start (data is stored in the named volume ds-intern_pgdata)
docker compose --env-file .env -f docker/docker-compose.yml up -d

# check status - should say "(healthy)"
docker ps --filter name=nyc_taxi_pg

# stop (data is kept)
docker compose --env-file .env -f docker/docker-compose.yml down
```

Connection: `localhost:5433`, database `nyc_taxi`, user and password from `.env`.
Host port 5433 is used so it does not clash with a local Postgres on 5432.

## Progress

| Day | Topic | Status |
|-----|-------|--------|
| 1   | NYC Taxi data warehouse: Postgres 16 in Docker, download + chunked loader, star schema, 10 KPI queries, DuckDB benchmark, indexing | Done |
| 2   | Data quality audit and EDA: profiling, 16 pandera rules, CI quality gate, cleaning policy, 9 EDA charts, rule tests | Done |
| 3   | Statistics and experimentation (Olist): hypothesis tests, effect sizes, bootstrap, multiple comparisons, Simpson's paradox, power analysis | Done |
| 4   | Supervised ML: late-delivery risk model with leakage-safe features, time split, 4 models, business threshold, MLflow registry | Done |
| 5   | Time-series forecasting: hourly taxi demand per zone, baselines, statsforecast, global LightGBM, rolling-origin backtest, Optuna, SHAP | Done |
| 6   | Unsupervised learning: cleaning, cohort retention, RFM features, KMeans vs GMM segments, CLV, stability | Done |
| 7   | MLOps: FastAPI service with MLflow registry model, prediction logging, Docker + compose, tests + CI, batch scoring, Evidently monitoring, load test | Done |

## Day 1: star schema

![Star schema](reports/day1_schema.png)

`fact_trips` (one row per trip) links to `dim_vendor`, `dim_payment_type`, `dim_date` and
`dim_zone`. `dim_zone` is used twice, for pickup and dropoff. DDL: [`sql/001_schema.sql`](sql/001_schema.sql).

```bash
# download raw data (skips files that already exist)
uv run python -m ingest.download

# create the tables (safe to re-run)
docker exec -i nyc_taxi_pg psql -U postgres -d nyc_taxi < sql/001_schema.sql

# load zones + all six months (about 10 minutes; safe to re-run)
uv run python -m ingest.load_postgres
# or reload a single month
uv run python -m ingest.load_postgres --months 2024-03
```

The loader reads each Parquet file in batches of 500,000 rows and streams them into
Postgres with `COPY`. Each month is loaded in one transaction: delete that month's rows,
insert the new ones, and record the run in `load_batch`. Re-running replaces a month
instead of duplicating it. If a run fails halfway, the transaction rolls back.
Trips whose pickup time falls outside the file's month are dropped and counted
in `load_batch.rows_dropped`.

## Day 1: KPI queries

[`sql/002_kpis.sql`](sql/002_kpis.sql) answers 10 business questions with CTEs and window
functions (`LAG`, `RANK`, `DENSE_RANK`, rolling `AVG`, `PERCENTILE_CONT`). Run them in
DBeaver, or:

```bash
docker exec -i nyc_taxi_pg psql -U postgres -d nyc_taxi < sql/002_kpis.sql
```

Key findings (Jan-Jun 2024, 20.3M trips):

- Revenue grew from $79.5M (Jan) to $98.9M (Jun). The biggest jump was March (+21% MoM),
  and the peak was May ($105.7M).
- JFK and LaGuardia are the top 2 pickup zones by revenue (20% of all revenue together).
- Airport trips are 9.8% of trips but 26.8% of revenue.
- Credit-card riders tip about 22% of the fare. Cash tips are not recorded by TLC.
- The busiest hour of the week is Thursday 18:00, and weekday evening rush hours dominate.
- Median trip time is 11.7 min from Manhattan pickups and 33.7 min from Queens pickups.
- No zone with meaningful revenue fell more than 20% from Jan to Jun. Only 3 Staten Island
  zones with 1-9 trips a month did.

## Day 1: Postgres vs DuckDB, and indexing

```bash
# the 3 heaviest KPI queries in both engines (median of 3 runs, results compared)
uv run python -m benchmark.compare_engines

# one index with EXPLAIN ANALYZE before and after
docker exec -i nyc_taxi_pg psql -U postgres -d nyc_taxi < sql/004_index_explain.sql
```

| Query | Postgres 16 | DuckDB on Parquet | Speed-up |
|---|---:|---:|---:|
| Q4 Busiest hour of week | 33.7 s | 1.0 s | 34x |
| Q8 Share of airport trips | 22.3 s | 1.9 s | 12x |
| Q9 Median duration by borough | 46.2 s | 3.2 s | 15x |

Both engines return identical results. DuckDB reads only the columns a query needs from
the columnar Parquet files, while Postgres reads whole rows. Details:
[`reports/day1_benchmark.md`](reports/day1_benchmark.md).

A covering index `(pickup_datetime) INCLUDE (total_amount)` cut a one-week dashboard query
from 23.6 s to 1.0 s (Index Only Scan). A plain index on `pickup_datetime` was not used for
that query. Details: [`reports/day1_index.md`](reports/day1_index.md).

## Day 2: Data quality audit and EDA

The audit runs on the **raw** Parquet files, exactly as TLC published them.

```bash
uv run python -m quality.profile        # 1. profile every column -> reports/day2/profile.md
uv run python -m quality.schema         # 2-3. 16 rules -> reports/day2/validation_report.md
uv run python -m quality.run_checks --month 2024-01 --max-failure-pct 5   # 4. CI gate
uv run python -m quality.clean          # 5. cleaning policy -> data/processed/*.parquet
uv run jupyter lab notebooks/day2_eda.ipynb                                # 6. EDA
uv run pytest                           # 7. tests
```

| Step | Code | Output |
|---|---|---|
| Profiling (dtype, null %, distinct, min/max, top values) | [`src/quality/profile.py`](src/quality/profile.py) | [`profile.md`](reports/day2/profile.md) |
| 16 validation rules as a pandera `DataFrameSchema` (13 error, 3 warn) | [`src/quality/schema.py`](src/quality/schema.py) | [`validation_report.md`](reports/day2/validation_report.md) |
| CI quality gate: exit 0 pass, 1 failure rate above threshold, 2 cannot run | [`src/quality/run_checks.py`](src/quality/run_checks.py) | exit code (+ optional JSON) |
| Cleaning policy (drop / cap / impute / keep-and-flag) | [`src/quality/clean.py`](src/quality/clean.py) | [`cleaning_policy.md`](reports/day2/cleaning_policy.md) |
| EDA: 9 charts, each with a takeaway | [`src/eda/charts.py`](src/eda/charts.py) | [`day2_eda.ipynb`](notebooks/day2_eda.ipynb), `reports/figures/day2_*.png` |
| Rule tests: one good row and one bad row per rule | [`tests/test_schema_rules.py`](tests/test_schema_rules.py) | 37 tests in total |

Key findings:

- About 4-5% of raw rows per month break at least one error rule. The main causes are
  zero distance (1.8%), negative fares from refunds (1.6%), and 0 or 7+ passengers (1.1%).
- "Total = sum of components" fails for 29% of rows, but **the money is correct**. Vendor 1
  records the $2.50 congestion surcharge in both `extra` and `congestion_surcharge`, and
  Flex Fare trips leave the surcharge column NULL. This rule is therefore a warning, not an error.
- Cleaning keeps 96.7% of rows (19,656,373). Every error rule passes on the cleaned data.
- EDA: card riders tip about 25%, demand peaks on Thursday at 18:00, Manhattan has 89% of
  pickups, and fare follows duration (0.94) and distance (0.91) with a $70 JFK flat-fare band.

![Hour x weekday demand](reports/figures/day2_04_hour_weekday_heatmap.png)

## Day 3: Does late delivery hurt customer satisfaction? (Olist)

Data: [Olist Brazilian E-Commerce](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
(9 tables, about 100k orders, 2016-2018). Download the zip from Kaggle into `data/raw/olist/` and unzip it.

```bash
uv run python -m olist.load               # 1. 9 tables -> Postgres database "olist"
uv run python -m olist.order_table        # 2. order-level analytical table
uv run python -m olist.analysis q1        # 3. late vs on-time review scores
uv run python -m olist.analysis bootstrap # 4. bootstrap CI vs t-interval
uv run python -m olist.analysis states    # 5. lateness by state + multiple comparisons
uv run python -m olist.analysis simpson   # 6. Simpson's paradox / confounding check
uv run python -m olist.experiment         # 7. power analysis + experiment plan
```

**Reuse:** the Day 1 Postgres code (connect, run a SQL file, bulk `COPY`) was moved into
[`src/ds_intern/db.py`](src/ds_intern/db.py), and both the taxi loader and the Olist loader use it.
The Day 2 profiler checks the new order table.

| Task | Report | Result |
|---|---|---|
| 1. Load + ER diagram | [`er_diagram.md`](reports/day3/er_diagram.md) | 9 tables, keys and 6 enforced foreign keys, chosen after checking the data |
| 2. Order table | [`order_table.md`](reports/day3/order_table.md) | 96,470 delivered orders, 6.8% late |
| 3. Late vs reviews | [`q1_late_vs_reviews.md`](reports/day3/q1_late_vs_reviews.md) | Late orders score **2.02 stars lower** (Mann-Whitney r = -0.64, large; Cramér's V = 0.42) |
| 4. Bootstrap CI | [`q1_bootstrap_ci.md`](reports/day3/q1_bootstrap_ci.md) | 95% CI [-2.06, -1.98], matching the Welch t-interval to within 0.001 |
| 5. Lateness by state | [`q2_lateness_by_state.md`](reports/day3/q2_lateness_by_state.md) | 3-21% late by state; 124 of 351 pairs differ after Bonferroni |
| 6. Simpson's paradox | [`q3_simpson_check.md`](reports/day3/q3_simpson_check.md) | Same effect inside every region and category; adjusted effect -2.01 |
| 7. Experiment design | [`q4_experiment_plan.md`](reports/day3/q4_experiment_plan.md) | 2,593 reviewed orders per group for 0.1 stars, but the realistic effect is 0.016-0.05 stars |

## Day 4: Late-delivery risk model (Olist)

Predict at order approval whether an order will arrive after its estimated date.

```bash
uv run python -m delivery_model.features   # leakage-safe features -> data/processed/
uv run python -m delivery_model.train      # 7 configurations, MLflow tracking + registry
uv run python -m delivery_model.diagnose   # why the test period behaves differently
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse runs: http://127.0.0.1:5000
```

| Task | Where | Result |
|---|---|---|
| 1. Problem framing | [`problem_framing.md`](reports/day4/problem_framing.md) | Target, prediction moment (approval), allowed vs leakage features |
| 2. Features | [`features.md`](reports/day4/features.md) | 25 features, incl. haversine distance and **point-in-time** seller and route history (only deliveries completed before approval) |
| 3. Time split | [`model_report.md`](reports/day4/model_report.md) | Train 2016-17, validate Jan-Apr 2018, test May-Aug 2018. A random split overstated ROC-AUC: 0.80 vs 0.66 |
| 4. Models | `src/delivery_model/pipeline.py` | Pipeline + ColumnTransformer; dummy, logistic regression, random forest, LightGBM, each with and without `class_weight` |
| 5. Metrics | [`model_report.md`](reports/day4/model_report.md) | ROC-AUC, PR-AUC, precision/recall/F1, confusion matrix, calibration. The dummy is 89% accurate and useless |
| 6. Business threshold | [`model_report.md`](reports/day4/model_report.md), [`test_diagnosis.md`](reports/day4/test_diagnosis.md) | Saves 24% vs no model on validation. In the calm test period a 5 BRL action does not pay off; a 1 BRL action saves 28% |
| 7. MLflow | `mlflow.db`, `mlruns/` (local, not in git) | 16 runs; `late_delivery_model` version 2 = `champion` |

Most important feature: `slack_days` (promised days minus the route's usual delivery time).

## Day 5: Hourly taxi demand forecasting (20 zones)

Forecast hourly pickups for the 20 busiest zones, made each day at 00:00 for the next 24 hours.
Every feature is known at that moment (tested with a series whose values reveal their time).

```bash
uv run python -m demand.data          # SQL hour grid (zeros kept) -> data/processed/
uv run python -m demand.decompose     # MSTL decomposition for 3 zones
uv run python -m demand.evaluate baselines
uv run python -m demand.statistical   # statsforecast on 3 zones (~40 min)
uv run python -m demand.lgbm          # global LightGBM, default settings
uv run python -m demand.tune          # Optuna, 40 trials, CV on May; then June backtest
uv run python -m demand.explain       # SHAP
```

| Method (June backtest, 4 weekly folds, 20 zones) | MAE | WAPE | MASE |
|---|---:|---:|---:|
| **LightGBM, Optuna-tuned** | **20.49** | **13.8%** | **0.767** |
| LightGBM, default | 21.21 | 14.3% | 0.795 |
| Seasonal moving average (4 weeks), best baseline | 21.75 | 14.7% | 0.814 |
| Seasonal naive (same hour last week) | 27.95 | 18.8% | 1.054 |

Statistical models (MSTL + ETS, AutoARIMA) were worse than seasonal naive on the 3 zones they
ran on. MAPE is undefined here because of hours with 0 pickups; WAPE and MASE are used instead.
SHAP shows the model mainly follows the same hour last week. It under-forecasts peaks and
under-reacts to holidays, and the dispatcher notes in [`shap.md`](reports/day5/shap.md) explain
how to use that.
Reports: [`reports/day5/`](reports/day5/).

## Day 6: Customer segmentation, cohorts and CLV (Online Retail II)

Data: [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii)
(download the zip into `data/raw/online_retail/` and unzip it).

```bash
uv run python -m retail.data          # read the Excel once -> Parquet
uv run python -m retail.clean         # documented cleaning rules
uv run python -m retail.cohort        # retention matrix + heatmap
uv run python -m retail.features      # RFM + behaviour features
uv run python -m retail.cluster --k 5 # KMeans vs GMM, PCA
uv run python -m retail.segments      # named segments + actions
uv run python -m retail.clv           # historic + 6-month CLV
uv run python -m retail.stability     # bootstrap ARI + time window
```

| Segment | Customers | Revenue share | Action |
|---|---:|---:|---|
| Champions | 1,371 | 76% | Loyalty / VIP, no discounts |
| At Risk | 1,800 | 14% | Win-back before the autumn peak |
| New Customers | 1,209 | 6% | Onboarding, second-order incentive |
| Hibernating | 1,355 | 2% | Low-cost reminders, then stop |
| Serial Returners | 117 | 2% | Investigate the return causes |

Segments are stable (bootstrap ARI 0.93). The 6-month CLV estimate is an optimistic upper bound:
the method over-predicted by 44% in an out-of-time check, and [`clv.md`](reports/day6/clv.md)
explains why.
Reports: [`reports/day6/`](reports/day6/).

## Day 7: Deploying the late-delivery model (MLOps)

The Day 4 champion runs as a production-style service. The API loads the model from the
**MLflow registry by alias** (`models:/late_delivery_model@champion`), not from a file path.

```bash
# start Postgres + MLflow server + API (image: multi-stage, non-root, slim, pinned deps)
docker compose --env-file .env -f docker/docker-compose.yml --profile serving up -d --build
uv run python -m serving.promote        # copy the champion into the MLflow server registry
docker compose --env-file .env -f docker/docker-compose.yml --profile serving restart api
# http://localhost:8000/docs  (POST /predict, POST /predict/batch, GET /health, GET /model-info)

uv run python -m serving.batch                  # daily job: score yesterday's orders
uv run python -m serving.batch --backfill 2018-05-01 2018-08-31

uv run python -m serving.monitor_prep           # monitoring data (project env)
uv run --isolated --no-project --with-requirements monitoring/requirements.txt \
    python monitoring/drift_report.py           # Evidently (needs pandas 2: isolated env)

uv run python -m loadtest.export_orders
uv run locust -f loadtest/locustfile.py --headless -u 10 -r 10 -t 60s \
    --host http://localhost:8000 --csv reports/day7/loadtest/u10
uv run python -m loadtest.report
```

| Piece | Result |
|---|---|
| API | Pydantic validation (negative freight, unknown state, bad dates -> 422); same feature code as Day 4 (parity test) |
| Prediction log | Every prediction -> Postgres `predictions_log` (request id, time, features, probability, model version, latency) |
| Docker image | `ds-intern-api:1.0` = **1.33 GB** (Python venv 850 MB: pyarrow, scipy, pandas, mlflow, sklearn); runs as uid 10001 |
| Tests + CI | 122 tests, `serving` coverage **78%** (gate 70%); GitHub Actions: ruff, pytest, docker build; pre-commit hooks |
| Batch job | 123 days backfilled, 25,975 orders scored; retries with back-off, audit table `batch_runs`, re-runs are idempotent |
| Monitoring | 44% of features drifted, prediction drift 0.45, PR-AUC 0.064 vs 0.242 in validation -> alerts fire; Aug 2018 ROC-AUC 0.48 = retrain |
| Load test | 10 users: p50 76 ms, p95 230 ms, 23.8 req/s, 0 failures. 50 users: past capacity (p95 2.4 s, 26.9 req/s) |

Reports: [`monitoring.md`](reports/day7/monitoring.md) (alert rules + retraining policy),
[`loadtest.md`](reports/day7/loadtest.md).
