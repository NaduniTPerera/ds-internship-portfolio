"""Summarise locust CSV results into reports/day7/loadtest.md.

    uv run python -m loadtest.report
"""

import sys

import pandas as pd

from ds_intern.config import PROJECT_ROOT

OUT_DIR = PROJECT_ROOT / "reports" / "day7"
RUNS = {"10 users": "u10", "50 users": "u50"}


def main() -> int:
    rows = []
    for label, prefix in RUNS.items():
        stats = pd.read_csv(OUT_DIR / "loadtest" / f"{prefix}_stats.csv")
        for r in stats.to_dict("records"):
            rows.append(
                f"| {label} | {r['Name']} | {r['Request Count']:,} | {r['Failure Count']:,} "
                f"| {r['50%']:.0f} | {r['95%']:.0f} | {r['99%']:.0f} | {r['Requests/s']:.1f} |")
    lines = [
        "# Day 7 - Load test (locust)",
        "",
        "Target: the docker-compose API (`ds_api`, 4 uvicorn workers x 4 prediction threads) "
        "on Docker Desktop (WSL2 VM: 12 CPUs, 3.7 GB RAM, shared with MLflow and Postgres). "
        "Each run lasts 60 s; users wait 0.1-0.5 s between calls. Traffic mix: 80% single "
        "`/predict`, 10% `/predict/batch` with 10 orders, 10% `/health`. Payloads are 1,909 "
        "real orders from May 2018 (`loadtest/export_orders.py`).",
        "",
        "| Run | Endpoint | Requests | Failures | p50 (ms) | p95 (ms) | p99 (ms) | Requests/s |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "## Reading the numbers",
        "",
        "- One prediction costs about 34 ms of CPU inside the container (300-tree random "
        "forest ~28 ms, preprocessing ~8 ms; feature building is 0.1 ms). That sets the "
        "ceiling.",
        "- **10 users** is below capacity: p50 is close to the raw prediction time.",
        "- **50 users** is past capacity: throughput hardly rises, requests queue, and "
        "latency grows. The service stays correct (no failures); it just gets slower.",
        "",
        "## What was fixed during the test",
        "",
        "The first runs failed with connection resets and multi-second latencies:",
        "",
        "1. **Thread contention:** FastAPI ran up to 40 CPU-bound predictions per worker at "
        "once; Python executes one at a time per process, so they starved the event loop and "
        "uvicorn killed workers as unresponsive. Fix: `PREDICT_THREADS=4` per worker.",
        "2. **Model threads:** the forest was trained with `n_jobs=-1` (all cores), which "
        "starts a thread pool per request. Fix: `single_threaded()` sets `n_jobs=1` at load.",
        "3. **Logging errors:** NaN features are not valid JSON for Postgres. Fix: "
        "`json_safe()` stores them as null; one reused connection per worker for log writes.",
        "",
        "## How to scale further",
        "",
        "- More workers / replicas (CPU-bound work scales with processes, not threads).",
        "- A smaller forest (fewer or shallower trees) or LightGBM: lower cost per prediction.",
        "- Use `/predict/batch` for bulk scoring: 10 orders cost about the same as one.",
        "",
    ]
    (OUT_DIR / "loadtest.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
