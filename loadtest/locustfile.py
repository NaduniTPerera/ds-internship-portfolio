"""Load test for the late-delivery API (Day 7 Task 8).

Payloads are real orders exported by `uv run python -m loadtest.export_orders`.

    uv run locust -f loadtest/locustfile.py --headless -u 50 -r 10 -t 60s \
        --host http://localhost:8000 --csv reports/day7/loadtest/u50 --only-summary
"""

import json
import random
from pathlib import Path

from locust import HttpUser, between, task

ORDERS = json.loads((Path(__file__).resolve().parents[1] / "data" / "processed"
                     / "loadtest_orders.json").read_text(encoding="utf-8"))


class ApiUser(HttpUser):
    wait_time = between(0.1, 0.5)

    @task(8)
    def predict_one(self):
        self.client.post("/predict", json=random.choice(ORDERS), name="POST /predict")

    @task(1)
    def predict_batch(self):
        self.client.post("/predict/batch", json={"orders": random.sample(ORDERS, 10)},
                         name="POST /predict/batch (10)")

    @task(1)
    def health(self):
        self.client.get("/health", name="GET /health")
