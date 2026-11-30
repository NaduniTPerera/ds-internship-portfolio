"""Train, compare, select, test and register the late-delivery model (Day 4 Tasks 3-7).

Steps:
  1. Time split (train / validation / test).
  2. Evidence: random split vs time split for the same model.
  3. Fit 7 configurations (dummy + 3 models x {no weighting, class_weight='balanced'})
     on train; evaluate on validation; choose each model's cost-optimal threshold.
     Every configuration is an MLflow run (params, metrics, plots, model artifact).
  4. Select the configuration with the lowest validation cost; evaluate it ONCE on
     the test period with the threshold chosen on validation.
  5. Register it in the MLflow Model Registry as 'late_delivery_model' (alias 'champion').
  6. Write reports/day4/model_report.md and charts.

Usage:
    uv run python -m delivery_model.train
    uv run mlflow ui --backend-store-uri sqlite:///mlflow.db     # then open http://127.0.0.1:5000
"""

import argparse
import logging
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import skops.io as skops_io  # noqa: E402
from mlflow.models import infer_signature  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from delivery_model import evaluate as ev  # noqa: E402
from delivery_model.features import FEATURES, load_features  # noqa: E402
from delivery_model.pipeline import MODEL_NAMES, SEED, make_pipeline, to_xy  # noqa: E402
from delivery_model.split import TEST_START, VAL_START, split_summary, time_split  # noqa: E402
from ds_intern.config import PROJECT_ROOT  # noqa: E402
from eda import charts  # noqa: E402

logger = logging.getLogger(__name__)

TRACKING_URI = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
ARTIFACT_ROOT = (PROJECT_ROOT / "mlruns").as_uri()
EXPERIMENT = "late_delivery_risk"
REGISTERED_NAME = "late_delivery_model"
# v1: the handbook feature list. v2: + route delivery-time expectation, slack and the
# recent (30-day) late rate, added after v1 could not save money in a calm period.
FEATURE_SET = "v2"
REPORT_PATH = PROJECT_ROOT / "reports" / "day4" / "model_report.md"


def setup_mlflow() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=ARTIFACT_ROOT)
    mlflow.set_experiment(EXPERIMENT)


def save_figure(fig: plt.Figure, name: str) -> None:
    fig.savefig(charts.FIGURE_DIR / name, bbox_inches="tight")


# --------------------------------------------------------------------------- step 2
def random_vs_time_split(df: pd.DataFrame, splits: dict) -> dict:
    """Same model, two ways of splitting: how optimistic is a random split?"""
    pre_test = pd.concat([splits["train"], splits["val"]])
    rnd_train, rnd_val = train_test_split(pre_test, test_size=len(splits["val"]),
                                          random_state=SEED, stratify=pre_test["is_late"])
    results = {}
    for label, train, val in [("random split", rnd_train, rnd_val),
                              ("time split", splits["train"], splits["val"])]:
        X_tr, y_tr = to_xy(train)
        X_va, y_va = to_xy(val)
        pipe = make_pipeline("lightgbm").fit(X_tr, y_tr)
        results[label] = roc_auc_score(y_va, pipe.predict_proba(X_va)[:, 1])
    with mlflow.start_run(run_name="split_comparison", tags={"feature_set": FEATURE_SET}):
        mlflow.log_metrics({"auc_random_split": results["random split"],
                            "auc_time_split": results["time split"]})
    return results


# --------------------------------------------------------------------------- step 3
def run_config(name: str, weighted: bool, data: dict) -> dict:
    run_name = name + ("_balanced" if weighted else "")
    X_tr, y_tr, X_va, y_va = data["X_train"], data["y_train"], data["X_val"], data["y_val"]
    with mlflow.start_run(run_name=run_name, tags={"feature_set": FEATURE_SET}) as run:
        started = time.perf_counter()
        pipe = make_pipeline(name, weighted).fit(X_tr, y_tr)
        fit_seconds = time.perf_counter() - started
        p_val = pipe.predict_proba(X_va)[:, 1]

        threshold, cost = ev.best_threshold(y_va, p_val)
        m = ev.classification_metrics(y_va, p_val, threshold)
        no_model = ev.baseline_costs(y_va)["no_model"]

        model_params = {k: v for k, v in pipe.named_steps["model"].get_params().items()
                        if isinstance(v, (int, float, str, bool)) or v is None}
        mlflow.log_params({
            "model": name, "class_weight": "balanced" if weighted else "none",
            "feature_set": FEATURE_SET,
            "n_features": len(FEATURES), "train_rows": len(X_tr), "val_rows": len(X_va),
            "val_start": VAL_START.date(), "test_start": TEST_START.date(),
            "cost_fn": ev.COST_FN, "cost_fp": ev.COST_FP,
            **{f"model__{k}": v for k, v in model_params.items()},
        })
        mlflow.log_metrics({
            **{f"val_{k}": float(v) for k, v in m.items()},
            "val_cost": cost, "val_cost_no_model": no_model,
            "val_savings_vs_no_model": no_model - cost, "fit_seconds": fit_seconds,
        })
        for fig, artifact in [
            (ev.plot_calibration({run_name: (y_va, p_val)}), "plots/calibration.png"),
            (ev.plot_pr_curves({run_name: (y_va, p_val)}, y_va.mean()), "plots/pr_curve.png"),
            (ev.plot_cost_curve(y_va, p_val, f"Cost vs threshold: {run_name}"),
             "plots/cost_curve.png"),
            (ev.plot_confusion(m, f"{run_name}, validation, t={threshold:.3f}"),
             "plots/confusion_matrix.png"),
        ]:
            mlflow.log_figure(fig, artifact)
            plt.close(fig)
        signature = infer_signature(X_va.head(200), p_val[:200])
        # MLflow saves sklearn models with skops (safer than pickle). skops only loads
        # types it is told to trust; these are the types of our own pipeline.
        trusted = skops_io.get_untrusted_types(data=skops_io.dumps(pipe))
        info = mlflow.sklearn.log_model(pipe, name="model", signature=signature,
                                        input_example=X_va.head(3),
                                        skops_trusted_types=trusted)
        logger.info("%-28s ROC-AUC %.3f  PR-AUC %.3f  t=%.3f  cost %9.0f  (%.0f s)",
                    run_name, m["roc_auc"], m["pr_auc"], threshold, cost, fit_seconds)
    return {"run_name": run_name, "model": name, "weighted": weighted, "run_id": run.info.run_id,
            "model_uri": info.model_uri, "pipe": pipe, "p_val": p_val, "metrics": m,
            "cost": cost, "no_model": no_model}


# --------------------------------------------------------------------------- report
def selected_history() -> list[dict]:
    """The selected run of every feature set, from MLflow (oldest first)."""
    runs = mlflow.search_runs(experiment_names=[EXPERIMENT],
                              filter_string="tags.selected = 'true'",
                              order_by=["start_time ASC"])
    return [{"feature_set": r.get("tags.feature_set", "v1"),
             "run_name": r["tags.mlflow.runName"], "val_cost": r["metrics.val_cost"],
             "test_cost": r["metrics.test_cost"],
             "test_cost_no_model": r["metrics.test_cost_no_model"]}
            for _, r in runs.iterrows()]


def update_champion(version: str, val_cost: float) -> bool:
    """Point the 'champion' alias at the new version only if it is cheaper on validation."""
    client = MlflowClient()
    try:
        current = client.get_model_version_by_alias(REGISTERED_NAME, "champion")
        current_cost = client.get_run(current.run_id).data.metrics["val_cost"]
    except mlflow.exceptions.MlflowException:
        current_cost = float("inf")
    if val_cost < current_cost:
        client.set_registered_model_alias(REGISTERED_NAME, "champion", version)
        return True
    return False


def report(summary: pd.DataFrame, split_cmp: dict, results: list[dict], best: dict,
           test: dict, importance: pd.DataFrame, version: str,
           history: list[dict], is_champion: bool) -> str:
    rows = []
    for r in sorted(results, key=lambda r: r["cost"]):
        m = r["metrics"]
        rows.append(
            f"| {r['model']} | {'balanced' if r['weighted'] else 'none'} | {m['roc_auc']:.3f} "
            f"| {m['pr_auc']:.3f} | {m['brier']:.4f} | {m['accuracy_at_0.5']:.3f} "
            f"| {m['threshold']:.3f} | {m['precision']:.2f} | {m['recall']:.2f} "
            f"| {m['f1']:.2f} | {r['cost']:,.0f} | {r['no_model'] - r['cost']:,.0f} |")
    vm, tm = best["metrics"], test["metrics"]
    dummy = next(r for r in results if r["model"] == "dummy")["metrics"]
    unw = {r["model"]: r["metrics"] for r in results if not r["weighted"]}
    wtd = {r["model"]: r["metrics"] for r in results if r["weighted"]}
    return "\n".join([
        "# Day 4 - Late-delivery risk model: results",
        "",
        "Framing: [`problem_framing.md`](problem_framing.md). Features: "
        "[`features.md`](features.md). Code: `src/delivery_model/`. Every run is tracked in "
        f"MLflow (experiment `{EXPERIMENT}`); the selected model is registered as "
        f"`{REGISTERED_NAME}` version {version}"
        f"{' and is the current `champion`' if is_champion else ''} "
        f"(feature set {FEATURE_SET}).",
        "",
        "## 1. Time-based split",
        "",
        "| Split | From | To | Orders | Late | Late rate |",
        "|---|---|---|---:|---:|---:|",
        *[f"| {s.split} | {s._2} | {s.to} | {s.orders:,} | {s.late:,} | {s.late_rate:.1%} |"
          for s in summary.itertuples()],
        "",
        "**Why not a random split?** The model will score *future* orders. A random split "
        "mixes orders from the same weeks into training and evaluation, so the model learns "
        "each period's conditions and is graded on that same period. Measured with the same "
        f"LightGBM model: ROC-AUC **{split_cmp['random split']:.3f} with a random split** vs "
        f"**{split_cmp['time split']:.3f} with the time split**. The random split overstates "
        "performance. The late rate also changes from period to period (5.6% → 10.8% → "
        "4.4%), which only a time split reveals.",
        "",
        "## 2. Model comparison (validation, Jan-Apr 2018)",
        "",
        "Each model's threshold is the one that minimises the business cost on validation "
        "(Task 6). Sorted by cost.",
        "",
        "| Model | class_weight | ROC-AUC | PR-AUC | Brier | Accuracy @0.5 | Threshold "
        "| Precision | Recall | F1 | Cost (BRL) | Savings vs no model |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "![PR curves](../figures/day4_pr_curves.png)",
        "",
        "**Why accuracy is misleading here:** the dummy model that always says 'on time' "
        f"has **{dummy['accuracy_at_0.5']:.1%} accuracy** and catches zero late orders. Because "
        f"only {vm['base_rate']:.1%} of validation orders are late, accuracy rewards ignoring "
        "them. PR-AUC (no-skill level = the late rate) and the business cost measure what "
        "matters.",
        "",
        "**class_weight='balanced' vs no weighting:**",
        "",
        *[f"- {name}: PR-AUC {unw[name]['pr_auc']:.3f} → {wtd[name]['pr_auc']:.3f}, "
          f"Brier {unw[name]['brier']:.4f} → {wtd[name]['brier']:.4f}, "
          f"best threshold {unw[name]['threshold']:.3f} → {wtd[name]['threshold']:.3f}"
          for name in ["logistic_regression", "random_forest", "lightgbm"]],
        "",
        "Weighting tells the model that late orders matter about 15 times more. Its clearest "
        "effect is on the **probabilities**: they move far above the real late rate "
        f"(average Brier score {np.mean([unw[n]['brier'] for n in unw if n != 'dummy']):.4f} "
        f"→ {np.mean([wtd[n]['brier'] for n in wtd]):.4f}), so the best threshold moves up too. "
        "Its effect on *ranking* is smaller (average PR-AUC "
        f"{np.mean([unw[n]['pr_auc'] for n in unw if n != 'dummy']):.3f} → "
        f"{np.mean([wtd[n]['pr_auc'] for n in wtd]):.3f}). Because the threshold is tuned on "
        "cost afterwards, either way can work; unweighted models keep probabilities that "
        "mean what they say.",
        "",
        "![Calibration](../figures/day4_calibration.png)",
        "",
        "## 3. Business threshold (Task 6)",
        "",
        f"False negative (missed late order) = {ev.COST_FN:.0f} BRL; false positive "
        f"(unneeded message) = {ev.COST_FP:.0f} BRL. For perfectly calibrated probabilities "
        f"the best threshold would be {ev.COST_FP:.0f} / ({ev.COST_FP:.0f} + "
        f"{ev.COST_FN:.0f}) = {ev.COST_FP / (ev.COST_FP + ev.COST_FN):.3f}: flag an order when "
        "the expected cost of missing it is higher than the cost of a message.",
        "",
        f"**Selected model: {best['run_name']}** (lowest validation cost). Threshold "
        f"chosen on validation: **{vm['threshold']:.3f}**.",
        "",
        "![Cost curve](../figures/day4_cost_curve.png)",
        "",
        "| Period | Late rate | Cost: no model | Cost: message everyone | Cost: model "
        "| **Savings vs no model** | Flagged orders | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| Validation (Jan-Apr 2018) | {vm['base_rate']:.1%} | {best['no_model']:,.0f} "
        f"| {best['flag_everyone']:,.0f} | {best['cost']:,.0f} "
        f"| **{best['no_model'] - best['cost']:,.0f} BRL "
        f"({(best['no_model'] - best['cost']) / best['no_model']:.0%})** "
        f"| {vm['flagged_share']:.1%} | {vm['precision']:.2f} | {vm['recall']:.2f} "
        f"| {vm['f1']:.2f} |",
        f"| **Test (May-Aug 2018)** | {tm['base_rate']:.1%} | {test['no_model']:,.0f} "
        f"| {test['flag_everyone']:,.0f} | {test['cost']:,.0f} "
        f"| **{test['no_model'] - test['cost']:,.0f} BRL "
        f"({(test['no_model'] - test['cost']) / test['no_model']:.0%})** "
        f"| {tm['flagged_share']:.1%} | {tm['precision']:.2f} | {tm['recall']:.2f} "
        f"| {tm['f1']:.2f} |",
        "",
        f"Test ROC-AUC {tm['roc_auc']:.3f}, PR-AUC {tm['pr_auc']:.3f} (no-skill "
        f"{tm['base_rate']:.3f}).",
        "",
        "![Test confusion matrix](../figures/day4_confusion_test.png)",
        "",
        "## 4. What drives the predictions (permutation importance, validation)",
        "",
        "Each feature is shuffled in turn and the drop in validation PR-AUC is measured "
        "(5 repeats). Bigger drop = the model relies on it more.",
        "",
        "| Feature | Drop in PR-AUC |",
        "|---|---:|",
        *[f"| `{r.feature}` | {r.importance:.4f} ± {r.std:.4f} |"
          for r in importance.sort_values("importance", ascending=False).head(10).itertuples()],
        "",
        "![Feature importance](../figures/day4_feature_importance.png)",
        "",
        "## 5. Iteration history (from MLflow)",
        "",
        "The selected model of each feature set. The test period was looked at for v1; "
        "v2 was then chosen using validation only, the same way.",
        "",
        "| Feature set | Selected model | Validation cost | Test cost | Test cost, no model "
        "| Test savings |",
        "|---|---|---:|---:|---:|---:|",
        *[f"| {h['feature_set']} | {h['run_name']} | {h['val_cost']:,.0f} | "
          f"{h['test_cost']:,.0f} | {h['test_cost_no_model']:,.0f} "
          f"| {h['test_cost_no_model'] - h['test_cost']:,.0f} |" for h in history],
        "",
        "**What changed in v2:** v1 used only the handbook features. On the calm test period "
        "(4.4% late) it cost *more* than doing nothing, and even its best possible threshold "
        "saved only 15 BRL. It had no feature describing *current conditions*, so its "
        "predictions could not drop when lateness dropped. v2 adds the route's typical "
        "delivery time, the slack between promise and that typical time, and the late rate "
        "of the last 30 days, all computed only from deliveries completed before approval.",
        "",
        "**Why the test period loses money, and what to do about it:** see "
        "[`test_diagnosis.md`](test_diagnosis.md) (`uv run python -m delivery_model.diagnose`).",
        "",
        "## 6. Limitations and next steps",
        "",
        "- **The late rate drifts** (5.6% in training, 10.8% in validation, 4.4% in test). "
        "A threshold tuned in a high-lateness period flags more orders than needed in a "
        "calmer one. In production: monitor the late rate and retrain or re-tune "
        "regularly.",
        "- **Label delay:** an order's label is only known after delivery. The training "
        "set's last orders were delivered in early 2018, after the validation period "
        "started. A production pipeline should only train on orders that are already "
        "delivered.",
        "- **External events** (strikes, holidays, weather) drive many late deliveries and "
        "are not in the data. A calendar or logistics-status feed would help most.",
        "",
    ])


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description="Train and register the late-delivery model.").parse_args(
        argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s - %(message)s")
    for noisy in ("mlflow", "alembic", "urllib3", "git"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    charts.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    setup_mlflow()

    df = load_features()
    splits = time_split(df)
    summary = split_summary(splits)
    logger.info("Split:\n%s", summary.to_string(index=False))
    data = {}
    for part in ("train", "val", "test"):
        data[f"X_{part}"], data[f"y_{part}"] = to_xy(splits[part])

    split_cmp = random_vs_time_split(df, splits)
    logger.info("ROC-AUC random split %.3f vs time split %.3f",
                split_cmp["random split"], split_cmp["time split"])

    results = [run_config("dummy", False, data)]
    for name in MODEL_NAMES[1:]:
        for weighted in (False, True):
            results.append(run_config(name, weighted, data))

    best = min(results, key=lambda r: (r["cost"], -r["metrics"]["pr_auc"]))
    best["flag_everyone"] = ev.baseline_costs(data["y_val"])["flag_everyone"]

    # ---- test: once, with the validation threshold
    p_test = best["pipe"].predict_proba(data["X_test"])[:, 1]
    tm = ev.classification_metrics(data["y_test"], p_test, best["metrics"]["threshold"])
    test_base = ev.baseline_costs(data["y_test"])
    test = {"metrics": tm, "cost": ev.cost_at(data["y_test"], p_test, tm["threshold"]),
            **test_base}

    # ---- permutation importance on validation (original feature names)
    perm = permutation_importance(best["pipe"], data["X_val"], data["y_val"],
                                  scoring="average_precision", n_repeats=5,
                                  random_state=SEED, n_jobs=1)
    importance = pd.DataFrame({"feature": FEATURES, "importance": perm.importances_mean,
                               "std": perm.importances_std})

    # ---- figures for the report (also logged to the best run)
    curves = {r["run_name"]: (data["y_val"], r["p_val"]) for r in results
              if r["model"] in ("logistic_regression", "random_forest", "lightgbm")
              and not r["weighted"]}
    figs = {
        "day4_pr_curves.png": ev.plot_pr_curves(curves, data["y_val"].mean()),
        "day4_calibration.png": ev.plot_calibration({
            **curves, "lightgbm_balanced": (data["y_val"], next(
                r["p_val"] for r in results if r["run_name"] == "lightgbm_balanced"))}),
        "day4_cost_curve.png": ev.plot_cost_curve(
            data["y_val"], best["p_val"], f"Validation cost by threshold: {best['run_name']}"),
        "day4_confusion_test.png": ev.plot_confusion(
            tm, f"{best['run_name']}, TEST, threshold {tm['threshold']:.3f}"),
        "day4_feature_importance.png": ev.plot_importance(
            importance.sort_values("importance", ascending=False).head(12),
            f"Permutation importance: {best['run_name']}"),
    }
    with mlflow.start_run(run_id=best["run_id"]):
        mlflow.log_metrics({**{f"test_{k}": float(v) for k, v in tm.items()},
                            "test_cost": test["cost"], "test_cost_no_model": test["no_model"],
                            "test_savings_vs_no_model": test["no_model"] - test["cost"]})
        for name, fig in figs.items():
            save_figure(fig, name)
            mlflow.log_figure(fig, f"report/{name}")
            plt.close(fig)
        mlflow.set_tag("selected", "true")

    # ---- register
    version = mlflow.register_model(best["model_uri"], REGISTERED_NAME)
    is_champion = update_champion(version.version, best["cost"])
    logger.info("Registered %s version %s (%s, champion=%s); test cost %.0f vs no model %.0f",
                REGISTERED_NAME, version.version, best["run_name"], is_champion,
                test["cost"], test["no_model"])

    REPORT_PATH.write_text(report(summary, split_cmp, results, best, test, importance,
                                  version.version, selected_history(), is_champion),
                           encoding="utf-8")
    logger.info("Wrote %s", REPORT_PATH)
    return 0


if __name__ == "__main__":
    sys.exit(main())
