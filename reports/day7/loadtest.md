# Day 7 - Load test (locust)

Target: the docker-compose API (`ds_api`, 4 uvicorn workers x 4 prediction threads) on Docker Desktop (WSL2 VM: 12 CPUs, 3.7 GB RAM, shared with MLflow and Postgres). Each run lasts 60 s; users wait 0.1-0.5 s between calls. Traffic mix: 80% single `/predict`, 10% `/predict/batch` with 10 orders, 10% `/health`. Payloads are 1,909 real orders from May 2018 (`loadtest/export_orders.py`).

| Run | Endpoint | Requests | Failures | p50 (ms) | p95 (ms) | p99 (ms) | Requests/s |
|---|---|---:|---:|---:|---:|---:|---:|
| 10 users | GET /health | 126 | 0 | 6 | 38 | 1300 | 2.4 |
| 10 users | POST /predict | 997 | 0 | 78 | 230 | 1700 | 18.9 |
| 10 users | POST /predict/batch (10) | 128 | 0 | 89 | 240 | 440 | 2.4 |
| 10 users | Aggregated | 1,251 | 0 | 76 | 230 | 1700 | 23.8 |
| 50 users | GET /health | 153 | 0 | 99 | 240 | 320 | 2.6 |
| 50 users | POST /predict | 1,312 | 0 | 1600 | 2400 | 3200 | 21.9 |
| 50 users | POST /predict/batch (10) | 147 | 0 | 1800 | 2600 | 3100 | 2.5 |
| 50 users | Aggregated | 1,612 | 0 | 1600 | 2400 | 3100 | 26.9 |

## Reading the numbers

- One prediction costs about 34 ms of CPU inside the container (300-tree random forest ~28 ms, preprocessing ~8 ms; feature building is 0.1 ms). That sets the ceiling.
- **10 users** is below capacity: p50 is close to the raw prediction time.
- **50 users** is past capacity: throughput hardly rises, requests queue, and latency grows. The service stays correct (no failures); it just gets slower.

## What was fixed during the test

The first runs failed with connection resets and multi-second latencies:

1. **Thread contention:** FastAPI ran up to 40 CPU-bound predictions per worker at once; Python executes one at a time per process, so they starved the event loop and uvicorn killed workers as unresponsive. Fix: `PREDICT_THREADS=4` per worker.
2. **Model threads:** the forest was trained with `n_jobs=-1` (all cores), which starts a thread pool per request. Fix: `single_threaded()` sets `n_jobs=1` at load.
3. **Logging errors:** NaN features are not valid JSON for Postgres. Fix: `json_safe()` stores them as null; one reused connection per worker for log writes.

## How to scale further

- More workers / replicas (CPU-bound work scales with processes, not threads).
- A smaller forest (fewer or shallower trees) or LightGBM: lower cost per prediction.
- Use `/predict/batch` for bulk scoring: 10 orders cost about the same as one.
