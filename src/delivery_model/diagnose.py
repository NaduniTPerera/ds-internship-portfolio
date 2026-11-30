"""Why does the late-delivery model not save money in the test period? (Day 4, diagnosis)

Uses the test period ONLY for evaluation, never for choosing a model or threshold:
  1. For every model of the champion's feature set: cost on test at its validation
     threshold, and the best cost any threshold could reach on test (hindsight upper
     bound, labelled as such).
  2. Cost sensitivity: if an unneeded message cost less than 5 BRL, re-choose the
     threshold ON VALIDATION and check the result on test.

Usage:
    uv run python -m delivery_model.diagnose    -> reports/day4/test_diagnosis.md
"""

import argparse
import logging
import sys

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

from delivery_model import evaluate as ev
from delivery_model.features import load_features
from delivery_model.pipeline import to_xy
from delivery_model.split import time_split
from delivery_model.train import EXPERIMENT, REGISTERED_NAME, TRACKING_URI
from ds_intern.config import PROJECT_ROOT

logger = logging.getLogger(__name__)

REPORT_PATH = PROJECT_ROOT / "reports" / "day4" / "test_diagnosis.md"
MESSAGE_COSTS = [5.0, 2.0, 1.0, 0.5]


def best_cost_with(y, p, cost_fp: float) -> tuple[float, float]:
    curve = ev.cost_curve(y, p, cost_fp=cost_fp)
    row = curve.loc[curve["cost"] == curve["cost"].min()].iloc[-1]
    return float(row["threshold"]), float(row["cost"])


def cost_with(y, p, threshold: float, cost_fp: float) -> float:
    m = ev.classification_metrics(y, p, threshold)
    return ev.COST_FN * m["fn"] + cost_fp * m["fp"]


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description="Diagnose test-period cost.").parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s - %(message)s")
    logging.getLogger("mlflow").setLevel(logging.WARNING)
    mlflow.set_tracking_uri(TRACKING_URI)

    champion = MlflowClient().get_model_version_by_alias(REGISTERED_NAME, "champion")
    champion_run = MlflowClient().get_run(champion.run_id)
    feature_set = champion_run.data.tags["feature_set"]

    splits = time_split(load_features())
    X_val, y_val = to_xy(splits["val"])
    X_test, y_test = to_xy(splits["test"])
    no_model_test = ev.baseline_costs(y_test)["no_model"]

    runs = mlflow.search_runs(
        experiment_names=[EXPERIMENT],
        filter_string=f"tags.feature_set = '{feature_set}' and params.model != 'dummy'")
    rows, champion_p = [], None
    for _, r in runs.iterrows():
        model = mlflow.sklearn.load_model(f"runs:/{r.run_id}/model")
        p_val = model.predict_proba(X_val)[:, 1]
        p_test = model.predict_proba(X_test)[:, 1]
        t_val = r["metrics.val_threshold"]
        t_hind, c_hind = ev.best_threshold(y_test, p_test)
        rows.append({"model": r["tags.mlflow.runName"], "mean_p_val": p_val.mean(),
                     "mean_p_test": p_test.mean(), "t_val": t_val,
                     "test_cost_val_t": ev.cost_at(y_test, p_test, t_val),
                     "t_hindsight": t_hind, "test_cost_hindsight": c_hind})
        if r.run_id == champion.run_id:
            champion_p = (p_val, p_test)
    table = pd.DataFrame(rows).sort_values("test_cost_hindsight")

    sens = []
    for c_fp in MESSAGE_COSTS:
        t, val_cost = best_cost_with(y_val, champion_p[0], c_fp)
        sens.append({"cost_fp": c_fp, "threshold": t,
                     "val_saving": ev.COST_FN * y_val.sum() - val_cost,
                     "test_cost": cost_with(y_test, champion_p[1], t, c_fp)})
    sens = pd.DataFrame(sens)
    # the most expensive message cost at which the model still saves money on test
    pays = sens[sens["test_cost"] < no_model_test].sort_values("cost_fp", ascending=False)

    best_hindsight_saving = no_model_test - table["test_cost_hindsight"].min()
    lines = [
        "# Day 4 - Why the model does not save money in the test period",
        "",
        f"Champion: `{REGISTERED_NAME}` version {champion.version} "
        f"({champion_run.data.tags['mlflow.runName']}, feature set {feature_set}). "
        "The test period is used here only to *evaluate*, never to choose.",
        "",
        f"Test period (May-Aug 2018): {y_test.mean():.1%} late. Cost of doing nothing: "
        f"{no_model_test:,.0f} BRL.",
        "",
        "## 1. Could any threshold have worked?",
        "",
        "| Model | Mean predicted risk (val → test) | Validation threshold "
        "| Test cost at that threshold | Best threshold in hindsight | Best possible test cost "
        "| Best possible saving |",
        "|---|---|---:|---:|---:|---:|---:|",
        *[f"| {r.model} | {r.mean_p_val:.3f} → {r.mean_p_test:.3f} | {r.t_val:.3f} "
          f"| {r.test_cost_val_t:,.0f} | {r.t_hindsight:.3f} | {r.test_cost_hindsight:,.0f} "
          f"| {no_model_test - r.test_cost_hindsight:,.0f} |" for r in table.itertuples()],
        "",
        f"Even with hindsight, the best any model could save on test is "
        f"**{best_hindsight_saving:,.0f} BRL ({best_hindsight_saving / no_model_test:.1%})**.",
        "",
        "**Why:** a message (5 BRL) is only worth sending when the chance that the order is "
        f"late is above {ev.COST_FP:.0f} / ({ev.COST_FP:.0f} + {ev.COST_FN:.0f}) = "
        f"{ev.COST_FP / (ev.COST_FP + ev.COST_FN):.1%}. In the calm test period only "
        f"{y_test.mean():.1%} of orders are late, and with the information available at "
        "approval time the model finds almost no orders that risky. The mean predicted risk "
        "also barely moves between the stormy validation period (10.8% late) and the calm "
        "test period, so a threshold tuned in the storm flags far too many orders in the calm.",
        "",
        "## 2. Sensitivity: what if a proactive message were cheaper?",
        "",
        "Threshold re-chosen **on validation** for each message cost, then applied to test.",
        "",
        "| Cost of an unneeded message (BRL) | Threshold (from validation) "
        "| Validation saving vs no model | Test cost (no model: "
        f"{no_model_test:,.0f}) | Test saving |",
        "|---:|---:|---:|---:|---:|",
        *[f"| {s.cost_fp:g} | {s.threshold:.3f} | {s.val_saving:,.0f} | {s.test_cost:,.0f} "
          f"| {no_model_test - s.test_cost:,.0f} |" for s in sens.itertuples()],
        "",
        "## 3. Recommendation",
        "",
        "1. **Do not run the 5 BRL intervention on every order all the time.** In calm "
        "periods, doing nothing is about as good as anything the model can do.",
        "2. **Use it as a surge alert.** When lateness is high (like Jan-Apr 2018), the model "
        "saved about 24% of the cost on validation. Monitor the recent late rate and switch "
        "the proactive messages on when it rises.",
        "3. **Cheaper actions change the answer.** "
        + (f"With an unneeded message costing {pays.iloc[0]['cost_fp']:g} BRL or less (for "
           "example an automatic email or push notification instead of a shipping upgrade), "
           f"the same model saves {no_model_test - pays.iloc[0]['test_cost']:,.0f} BRL "
           f"({(no_model_test - pays.iloc[0]['test_cost']) / no_model_test:.0%}) even in the "
           "calm test period. "
           if len(pays) else "None of the tested message costs pays off in the calm period. ")
        + "The cheaper the action, the more orders it is worth flagging.",
        "4. **Use the ranking for operations.** Even when messages do not pay off, the risk "
        "score (ROC-AUC about 0.65-0.70) can still order shipments for priority handling.",
        "5. **Re-tune and monitor.** Re-choose the threshold regularly on recent data, and "
        "add features about external conditions (holidays, strikes, carrier capacity), "
        "which drive most late deliveries.",
        "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Best hindsight saving %.0f of %.0f; sensitivity:\n%s -> %s",
                best_hindsight_saving, no_model_test, sens.to_string(index=False), REPORT_PATH)
    return 0


if __name__ == "__main__":
    sys.exit(main())
