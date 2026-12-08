"""Stability of the customer segments (Day 6 Task 7).

1. Bootstrap: resample customers with replacement, refit scaler + K-Means on the
   resample, label ALL customers with that model, and compare with the original
   labels (Adjusted Rand Index; 1 = identical, 0 = chance).
2. Different time window: segment again as of 10 Jun 2011 and compare with today's
   segments for customers present in both (same-name share and ARI). Customers
   genuinely move between segments in 6 months, so segment PROFILES are compared too.

Usage:
    uv run python -m retail.stability
"""

import argparse
import logging
import sys

import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from ds_intern.config import PROJECT_ROOT
from retail.clean import load_clean
from retail.cluster import SEED, kmeans, setup_mlflow
from retail.clv import TODAY, segment_customers
from retail.features import FEATURES, customer_features, make_preprocessor

logger = logging.getLogger(__name__)

REPORT_PATH = PROJECT_ROOT / "reports" / "day6" / "stability.md"
K = 5
N_BOOT = 20
EARLIER = pd.Timestamp("2011-06-10")


def bootstrap_ari(f: pd.DataFrame, k: int = K, n_boot: int = N_BOOT,
                  seed: int = SEED) -> np.ndarray:
    prep = make_preprocessor().fit(f)
    reference = kmeans(prep.transform(f), k).labels_
    rng = np.random.default_rng(seed)
    scores = []
    for b in range(n_boot):
        sample = f.iloc[rng.integers(0, len(f), len(f))]
        p = make_preprocessor().fit(sample)
        model = kmeans(p.transform(sample), k, seed=seed + b + 1)
        scores.append(adjusted_rand_score(reference, model.predict(p.transform(f))))
    return np.array(scores)


def profile_row(prof: pd.DataFrame, segment: str) -> str:
    """One markdown row: a segment's medians in June vs December."""
    def pair(col: str, fmt: str) -> str:
        jun, dec = prof.at[segment, ("Jun 2011", col)], prof.at[segment, ("Dec 2011", col)]
        return f"{jun:{fmt}} / {dec:{fmt}}"
    return (f"| {segment} | {pair('recency_days', '.0f')} | {pair('frequency', '.0f')} "
            f"| {pair('monetary', ',.0f')} | {pair('return_rate', '.0%')} |")


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description="Segment stability.").parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s - %(message)s")
    for noisy in ("mlflow", "alembic"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    setup_mlflow()
    sales, returns = load_clean()

    f = customer_features(sales, returns)
    boot = bootstrap_ari(f)

    now = segment_customers(sales, returns, TODAY)
    before = segment_customers(sales, returns, EARLIER)
    both = now.index.intersection(before.index)
    same_name = (now.loc[both, "segment"] == before.loc[both, "segment"]).mean()
    ari_time = adjusted_rand_score(before.loc[both, "segment"], now.loc[both, "segment"])
    moves = pd.crosstab(before.loc[both, "segment"], now.loc[both, "segment"],
                        normalize="index")
    prof = pd.concat({"Jun 2011": before.groupby("segment")[FEATURES].median(),
                      "Dec 2011": now.groupby("segment")[FEATURES].median()}, axis=1)

    with mlflow.start_run(run_name="stability"):
        mlflow.log_params({"k": K, "n_bootstrap": N_BOOT, "earlier_snapshot": str(EARLIER.date())})
        mlflow.log_metrics({"bootstrap_ari_mean": float(boot.mean()),
                            "bootstrap_ari_min": float(boot.min()),
                            "time_window_ari": float(ari_time),
                            "time_window_same_segment_share": float(same_name)})

    order = ["Champions", "At Risk", "New Customers", "Hibernating", "Serial Returners"]
    cols = [c for c in order if c in moves.columns]
    lines = [
        "# Day 6 - Are the segments stable?",
        "",
        "Code: `src/retail/stability.py` (logged to MLflow, run `stability`).",
        "",
        f"## 1. Bootstrap ({N_BOOT} resamples of the customers)",
        "",
        "Each resample refits the scaler and K-Means (k = 5), labels all customers, and is "
        "compared with the original labels (Adjusted Rand Index: 1 = identical, 0 = chance).",
        "",
        f"**ARI mean {boot.mean():.2f}** (min {boot.min():.2f}, max {boot.max():.2f}, "
        f"std {boot.std():.2f}).",
        "",
        f"## 2. A different time window: {EARLIER:%d %b %Y} vs {TODAY:%d %b %Y}",
        "",
        f"{len(both):,} customers exist at both snapshots. **{same_name:.0%} keep the same "
        f"segment name; ARI {ari_time:.2f}.** Customers really do move in 6 months, so this is "
        "a mix of model stability and genuine behaviour change. Where customers went "
        "(rows = segment in June, columns = segment in December, % of the row):",
        "",
        "| June 2011 → | " + " | ".join(cols) + " |",
        "|---|" + "---:|" * len(cols),
        *[f"| **{r}** | " + " | ".join(f"{moves.at[r, c]:.0%}" if c in moves.columns else "-"
                                       for c in cols) + " |"
          for r in order if r in moves.index],
        "",
        "**Reading the movements:** the established segments are stable "
        f"(Champions {moves.at['Champions', 'Champions']:.0%}, Hibernating "
        f"{moves.at['Hibernating', 'Hibernating']:.0%}, Serial Returners "
        f"{moves.at['Serial Returners', 'Serial Returners']:.0%} keep their segment). "
        f"{moves.at['At Risk', 'Champions']:.0%} of June's At Risk customers became Champions "
        "again, which shows win-back is possible. New Customers mostly leave their segment "
        "(only "
        f"{moves.at['New Customers', 'New Customers']:.0%} stay), which is expected: after 6 "
        "months they are no longer new. "
        f"{moves.at['New Customers', 'At Risk']:.0%} moved to At Risk, "
        f"{moves.at['New Customers', 'Hibernating']:.0%} to Hibernating and only "
        f"{moves.at['New Customers', 'Champions']:.0%} to Champions, which supports the "
        "onboarding action for new customers.",
        "",
        "**Conclusion:** the segmentation is stable. Small changes in the data barely move it "
        f"(bootstrap ARI {boot.mean():.2f}), and the movements over time are explained by "
        "customers' real lifecycle rather than by an unstable model.",
        "",
        "**Do the segments mean the same thing?** Medians per segment at both snapshots:",
        "",
        "| Segment | Recency Jun / Dec | Orders Jun / Dec | Spend Jun / Dec (GBP) "
        "| Return rate Jun / Dec |",
        "|---|---|---|---|---|",
        *[profile_row(prof, s) for s in order if s in prof.index],
        "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    logger.info("bootstrap ARI mean %.3f min %.3f; time same-name %.3f ARI %.3f\n%s",
                boot.mean(), boot.min(), same_name, ari_time, moves.round(2).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
