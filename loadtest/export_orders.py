"""Export real orders as API payloads for the load test (data/processed, not in git)."""

import json
import sys

from ds_intern.config import PROCESSED_DATA_DIR
from serving.store import load_new_orders, order_payloads


def main() -> int:
    orders = order_payloads(load_new_orders("olist", "2018-05-01", "2018-05-08"))
    path = PROCESSED_DATA_DIR / "loadtest_orders.json"
    path.write_text(json.dumps(orders, default=str), encoding="utf-8")
    print(f"{len(orders)} payloads -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
