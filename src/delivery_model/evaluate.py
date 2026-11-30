"""Metrics, business-cost threshold and plots (Day 4 Tasks 5-6).

Costs: a missed late order (false negative) costs 30 BRL (support + churn);
an unneeded proactive message / upgrade (false positive) costs 5 BRL.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)

from eda import charts  # noqa: E402

COST_FN = 30.0
COST_FP = 5.0
THRESHOLDS = np.round(np.linspace(0, 1, 1001), 3)


def classification_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    """Threshold-free metrics (ROC-AUC, PR-AUC, Brier) plus metrics at `threshold`."""
    y = np.asarray(y).astype(int)
    pred = (np.asarray(p) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
        "brier": brier_score_loss(y, p), "base_rate": y.mean(),
        "accuracy_at_0.5": accuracy_score(y, (np.asarray(p) >= 0.5).astype(int)),
        "threshold": threshold, "precision": precision, "recall": recall, "f1": f1,
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "flagged_share": pred.mean(),
    }


def cost_curve(y: np.ndarray, p: np.ndarray, thresholds: np.ndarray = THRESHOLDS,
               cost_fn: float = COST_FN, cost_fp: float = COST_FP) -> pd.DataFrame:
    """Total cost of flagging orders with p >= threshold, for every threshold."""
    y = np.asarray(y).astype(bool)
    p = np.asarray(p, dtype=float)
    pos, neg = np.sort(p[y]), np.sort(p[~y])
    fn = np.searchsorted(pos, thresholds, side="left")           # late, p < t -> missed
    fp = len(neg) - np.searchsorted(neg, thresholds, side="left")  # on time, p >= t
    return pd.DataFrame({"threshold": thresholds, "fn": fn, "fp": fp,
                         "cost": cost_fn * fn + cost_fp * fp})


def best_threshold(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Threshold with the lowest total cost (ties: the higher threshold, fewer messages)."""
    curve = cost_curve(y, p)
    best = curve.loc[curve["cost"] == curve["cost"].min()].iloc[-1]
    return float(best["threshold"]), float(best["cost"])


def baseline_costs(y: np.ndarray, cost_fn: float = COST_FN,
                   cost_fp: float = COST_FP) -> dict:
    """Costs of the two no-model policies."""
    y = np.asarray(y).astype(int)
    return {"no_model": cost_fn * y.sum(),               # do nothing: every late order missed
            "flag_everyone": cost_fp * (len(y) - y.sum())}  # message every order


def cost_at(y: np.ndarray, p: np.ndarray, threshold: float) -> float:
    m = classification_metrics(y, p, threshold)
    return COST_FN * m["fn"] + COST_FP * m["fp"]


# --------------------------------------------------------------------------- plots
def plot_calibration(curves: dict[str, tuple[np.ndarray, np.ndarray]]) -> plt.Figure:
    charts.apply_style()
    colors = [charts.BLUE, charts.ORANGE, "#00b894", "#6a4ce2"]
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.plot([0, 1], [0, 1], color=charts.INK_2, linewidth=1, label="Perfectly calibrated")
    for (name, (y, p)), color in zip(curves.items(), colors, strict=False):
        frac, mean_p = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax.plot(mean_p, frac, marker="o", markersize=5, linewidth=2, color=color, label=name)
    ax.set_xlabel("Predicted probability of late delivery")
    ax.set_ylabel("Actual share of late orders")
    ax.set_title("Calibration on validation (10 equal-size bins)")
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    return fig


def plot_pr_curves(curves: dict[str, tuple[np.ndarray, np.ndarray]],
                   base_rate: float) -> plt.Figure:
    charts.apply_style()
    colors = [charts.BLUE, charts.ORANGE, "#00b894", "#6a4ce2"]
    fig, ax = plt.subplots(figsize=(8, 6))
    for (name, (y, p)), color in zip(curves.items(), colors, strict=False):
        precision, recall, _ = precision_recall_curve(y, p)
        ax.plot(recall, precision, linewidth=2, color=color,
                label=f"{name} (PR-AUC {average_precision_score(y, p):.3f})")
    ax.axhline(base_rate, color=charts.INK_2, linewidth=1,
               label=f"No skill = late rate ({base_rate:.1%})")
    ax.set_xlabel("Recall (share of late orders caught)")
    ax.set_ylabel("Precision (share of flags that are really late)")
    ax.set_title("Precision-recall on validation")
    ax.set_ylim(0, 1)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    return fig


def plot_cost_curve(y: np.ndarray, p: np.ndarray, title: str) -> plt.Figure:
    charts.apply_style()
    curve = cost_curve(y, p)
    base = baseline_costs(y)
    t, c = best_threshold(y, p)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(curve["threshold"], curve["cost"] / 1000, color=charts.BLUE, linewidth=2)
    ax.axhline(base["no_model"] / 1000, color=charts.ORANGE, linewidth=1.5,
               label=f"No model: {base['no_model']:,.0f} BRL")
    ax.plot([t], [c / 1000], "o", color=charts.INK, markersize=7)
    ax.annotate(f"best threshold {t:.3f}\ncost {c:,.0f} BRL", xy=(t, c / 1000),
                xytext=(14, 18), textcoords="offset points", fontsize=9, color=charts.INK)
    ax.set_xlabel("Decision threshold (flag the order if predicted probability ≥ threshold)")
    ax.set_ylabel("Total cost (thousand BRL)")
    ax.set_title(title)
    ax.set_xlim(0, 0.6)
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


def plot_confusion(m: dict, title: str) -> plt.Figure:
    charts.apply_style()
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(5.5, 4.6))
    ax.imshow(cm, cmap=charts.SEQUENTIAL)
    labels = [["True negative\n(on time, not flagged)", "False positive\n(on time, flagged)"],
              ["False negative\n(late, missed)", "True positive\n(late, flagged)"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n{labels[i][j]}", ha="center", va="center",
                    fontsize=9, color="white" if cm[i, j] > cm.max() / 2 else charts.INK)
    ax.set_xticks([0, 1], ["Predicted on time", "Predicted late"])
    ax.set_yticks([0, 1], ["Actually on time", "Actually late"])
    ax.grid(False)
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    return fig


def plot_importance(importance: pd.DataFrame, title: str) -> plt.Figure:
    charts.apply_style()
    imp = importance.sort_values("importance")
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(imp["feature"], imp["importance"], xerr=imp["std"], color=charts.BLUE,
            ecolor=charts.INK_2, height=0.6)
    ax.set_xlabel("Drop in validation PR-AUC when the feature is shuffled")
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig
