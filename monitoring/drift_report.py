"""Evidently drift reports + alert rules for the late-delivery model (Day 7 Task 7, step 2).

Runs in an ISOLATED environment because Evidently 0.7.23 does not support pandas 3
(the main project's version). It imports nothing from the project; its input is written
by `uv run python -m serving.monitor_prep`.

    uv run --isolated --no-project --with-requirements monitoring/requirements.txt \
        python monitoring/drift_report.py

Outputs:
    reports/day7/monitoring/drift_all_months.html   Evidently report (open in a browser)
    reports/day7/monitoring/drift_summary.json      machine-readable results + alerts
    reports/day7/monitoring.md                      summary, alert rules, retraining policy
"""

import json
from pathlib import Path

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.metrics import ValueDrift
from evidently.presets import DataDriftPreset

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "monitoring"
OUT = ROOT / "reports" / "day7" / "monitoring"
SUMMARY_MD = ROOT / "reports" / "day7" / "monitoring.md"

# Alert rules (Day 7 handbook): agreed thresholds, evaluated per period.
DRIFT_SHARE_ALERT = 0.30          # share of drifted features
PR_AUC_DROP_ALERT = 0.05          # absolute drop vs the validation baseline (needs labels)
PREDICTION_DRIFT_WARN = True      # the prediction distribution drifted (Evidently threshold)
CALENDAR_FEATURES = {"purchase_month"}   # always differs between two different periods


def run_drift(ref: pd.DataFrame, cur: pd.DataFrame, num: list[str], cat: list[str]):
    definition = DataDefinition(numerical_columns=num + ["prediction"], categorical_columns=cat)
    report = Report([DataDriftPreset(columns=num + cat), ValueDrift(column="prediction")])
    return report.run(current_data=Dataset.from_pandas(cur, data_definition=definition),
                      reference_data=Dataset.from_pandas(ref, data_definition=definition))


def parse(snapshot) -> dict:
    metrics = snapshot.dict()["metrics"]
    columns = {}
    for m in metrics:
        cfg = m.get("config", {})
        if cfg.get("type", "").endswith("ValueDrift"):
            method, threshold, value = cfg["method"], cfg["threshold"], float(m["value"])
            drifted = value < threshold if "p_value" in method else value >= threshold
            columns[cfg["column"]] = {"method": method, "value": value,
                                      "threshold": threshold, "drifted": drifted}
    prediction = columns.pop("prediction")
    features = columns
    share = sum(c["drifted"] for c in features.values()) / len(features)
    non_cal = {k: v for k, v in features.items() if k not in CALENDAR_FEATURES}
    return {"drift_share": share,
            "drift_share_excluding_calendar": sum(c["drifted"] for c in non_cal.values())
            / len(non_cal),
            "drifted_features": sorted(k for k, v in features.items() if v["drifted"]),
            "features": features, "prediction": prediction}


def alerts(period: str, drift: dict, perf: dict, baseline: dict) -> list[dict]:
    out = []
    if drift["drift_share"] > DRIFT_SHARE_ALERT:
        out.append({"period": period, "level": "ALERT", "rule": "data drift share > 30%",
                    "value": f"{drift['drift_share']:.0%} "
                             f"({drift['drift_share_excluding_calendar']:.0%} without calendar)"})
    if PREDICTION_DRIFT_WARN and drift["prediction"]["drifted"]:
        out.append({"period": period, "level": "WARN", "rule": "prediction drift",
                    "value": f"distance {drift['prediction']['value']:.2f} "
                             f"(threshold {drift['prediction']['threshold']})"})
    drop = baseline["pr_auc"] - perf["pr_auc"]
    if drop > PR_AUC_DROP_ALERT:
        out.append({"period": period, "level": "ALERT", "rule": "PR-AUC drop > 0.05",
                    "value": f"{perf['pr_auc']:.3f} vs {baseline['pr_auc']:.3f} "
                             f"(drop {drop:.3f})"})
    return out


def main() -> int:
    perf = json.loads((DATA / "performance.json").read_text(encoding="utf-8"))
    num, cat = perf["numerical_features"], perf["categorical_features"]
    ref = pd.read_parquet(DATA / "reference.parquet")
    cur = pd.read_parquet(DATA / "current.parquet")
    OUT.mkdir(parents=True, exist_ok=True)

    results, all_alerts = {}, []
    snap = run_drift(ref, cur, num, cat)
    snap.save_html(str(OUT / "drift_all_months.html"))
    results["all new months"] = parse(snap)
    all_alerts += alerts("all new months", results["all new months"], perf["current_all"],
                         perf["baseline"])
    for month, part in cur.groupby("month"):
        results[month] = parse(run_drift(ref, part, num, cat))
        all_alerts += alerts(month, results[month], perf["current_by_month"][month],
                             perf["baseline"])
        print(f"{month}: drift share {results[month]['drift_share']:.0%}")

    (OUT / "drift_summary.json").write_text(
        json.dumps({"results": results, "alerts": all_alerts}, indent=2), encoding="utf-8")
    SUMMARY_MD.write_text(markdown(perf, results, all_alerts), encoding="utf-8")
    print(f"{len(all_alerts)} alerts -> {SUMMARY_MD}")
    return 0


def interpretation(perf: dict, results: dict) -> list[str]:
    """Bullet points computed from the numbers (no pre-written conclusions)."""
    base = perf["baseline"]
    months = perf["current_by_month"]
    history = [f for f in results["all new months"]["drifted_features"]
               if "hist" in f or "recent" in f]
    random_like = [m for m, p in months.items() if p["roc_auc"] < 0.55]
    better = [m for m, p in months.items() if p["roc_auc"] >= base["roc_auc"]]
    ref = perf["reference"]
    lines = [
        f"- **Data drift is large.** {len(results['all new months']['drifted_features'])} of "
        f"{len(results['all new months']['features'])} features drifted; the biggest are the "
        f"history-based ones ({', '.join(f'`{f}`' for f in history)}), which grow and shift "
        "over time by construction. `purchase_month` always differs between two periods, so "
        "the share is also shown without it.",
        "- **PR-AUC depends on the late rate.** Its no-skill level equals the late rate, which "
        f"was {perf['reference']['late_rate']:.1%} in training and "
        f"{base['late_rate']:.1%} in validation but "
        f"{min(p['late_rate'] for p in months.values()):.1%}-"
        f"{max(p['late_rate'] for p in months.values()):.1%} in these months. So the table "
        "also shows PR-AUC relative to no-skill, and ROC-AUC, which does not depend on the "
        "late rate.",
    ]
    if better:
        lines.append(f"- **{', '.join(better)}: the PR-AUC alert is mostly a base-rate "
                     "effect.** ROC-AUC there is at or above the validation level "
                     f"({base['roc_auc']:.3f}); the model still ranks orders well, there are "
                     "just very few late orders.")
    if random_like:
        lines.append(f"- **{', '.join(random_like)}: the model is no better than random** "
                     "(ROC-AUC "
                     + ", ".join(f"{months[m]['roc_auc']:.3f}" for m in random_like)
                     + "; PR-AUC / no-skill "
                     + ", ".join(f"{months[m]['pr_auc'] / months[m]['late_rate']:.1f}x"
                                 for m in random_like)
                     + "). This is a real performance failure: retrain.")
    lines.append(f"- **Training scores are not a fair benchmark:** ROC-AUC "
                 f"{ref['roc_auc']:.3f} on the training data itself (the forest has seen "
                 "those orders). The validation baseline is the honest comparison.")
    return lines


def markdown(perf: dict, results: dict, all_alerts: list[dict]) -> str:
    base = perf["baseline"]
    overall = results["all new months"]
    top = sorted(overall["features"].items(), key=lambda kv: kv[1]["value"], reverse=True)[:8]
    rows = []
    for period, r in results.items():
        p = perf["current_all"] if period == "all new months" else perf["current_by_month"][period]
        rows.append(
            f"| {period} | {p['orders']:,} | {p['late_rate']:.1%} | {r['drift_share']:.0%} "
            f"| {r['drift_share_excluding_calendar']:.0%} | {r['prediction']['value']:.2f} "
            f"| {p['pr_auc']:.3f} | {p['pr_auc'] / p['late_rate']:.1f}x | {p['roc_auc']:.3f} |")
    ref = perf["reference"]
    lines = [
        "# Day 7 - Monitoring: training data vs the 'new' months",
        "",
        f"Model `{perf['model']['name']}` version {perf['model']['version']} (champion). "
        "Reference = training data (Sept 2016 - Dec 2017); current = the 'new' months "
        "(May - Aug 2018), treated as production traffic. Drift is measured with Evidently "
        "0.7 (Wasserstein distance for numbers, Jensen-Shannon for categories, threshold "
        "0.1). Labels (delivered late or not) are available for these months, so "
        "performance can be checked too.",
        "",
        "Interactive report: `reports/day7/monitoring/drift_all_months.html` (about 5 MB, "
        "not in git; regenerate it with the commands in the README and open it in a browser). "
        "Code: `src/serving/monitor_prep.py` (data) and "
        "`monitoring/drift_report.py` (Evidently, isolated environment).",
        "",
        "## Results",
        "",
        "| Period | Orders | Late rate | Drifted features | Drifted (no calendar) "
        "| Prediction drift (distance) | PR-AUC | PR-AUC / no-skill | ROC-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| *training (reference)* | {ref['orders']:,} | {ref['late_rate']:.1%} | | | "
        f"| {ref['pr_auc']:.3f} | {ref['pr_auc'] / ref['late_rate']:.1f}x | {ref['roc_auc']:.3f} |",
        f"| *validation baseline* | | | | | | {base['pr_auc']:.3f} | | {base['roc_auc']:.3f} |",
        *rows,
        "",
        "**Most drifted features (all new months):**",
        "",
        "| Feature | Method | Distance | Drifted |",
        "|---|---|---:|---|",
        *[f"| `{k}` | {v['method']} | {v['value']:.3f} | {'yes' if v['drifted'] else 'no'} |"
          for k, v in top],
        "",
        "## Alerts",
        "",
        "| Period | Level | Rule | Value |",
        "|---|---|---|---|",
        *[f"| {a['period']} | **{a['level']}** | {a['rule']} | {a['value']} |"
          for a in all_alerts],
        "",
        "## How to read these alerts",
        "",
        *interpretation(perf, results),
        "",
        "## Alert rules (production)",
        "",
        "| Signal | Check | Rule | Action |",
        "|---|---|---|---|",
        "| Data drift | Weekly, on the last 7 days of predictions_log | Drifted share > 30% for "
        "2 weeks in a row (excluding calendar features) | Open an investigation ticket |",
        "| Prediction drift | Weekly | Distance > 0.1 | Warning; review together with the late "
        "rate |",
        "| Performance | Monthly, when labels arrive (~4 weeks after approval) | PR-AUC drop "
        "> 0.05 vs validation **and** ROC-AUC drop > 0.03 | Trigger retraining (below) |",
        "| Late-rate shift | Weekly | Late rate outside the training range (e.g. < 3% or > 15%) "
        "| Re-tune the decision threshold (Day 4: costs depend on the late rate) |",
        "| Service health | Continuous | p95 latency > 200 ms or error rate > 1% | Page on-call |",
        "",
        "## Retraining policy",
        "",
        "1. **Scheduled:** retrain monthly on a rolling window (e.g. the last 12 months of "
        "delivered orders), even without alerts.",
        "2. **Triggered:** retrain early when the performance rule fires, or when data drift "
        "persists for 2 weeks.",
        "3. **Only delivered orders:** a training set may only contain orders whose outcome "
        "is known (label delay), with point-in-time features (Day 4).",
        "4. **Gate:** the new model must beat the current champion on the latest time-based "
        "validation window by business cost (Day 4), with no worse calibration.",
        "5. **Release:** register as a new version, run it in **shadow** (log its predictions "
        "next to the champion's) for one week, then move the `champion` alias. Rollback = "
        "point the alias back to the previous version; the API reloads on restart.",
        "6. **Threshold:** re-choose the decision threshold on the newest validation month "
        "every time, because the best threshold depends on the late rate.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
