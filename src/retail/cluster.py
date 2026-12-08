"""Customer clustering: choose k, KMeans vs Gaussian Mixture, PCA picture (Day 6 Task 4).

Usage:
    uv run python -m retail.cluster
    -> data/processed/customer_segments.parquet, reports/day6/clustering.md, MLflow runs
"""

import argparse
import logging
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.metrics import adjusted_rand_score, silhouette_score  # noqa: E402
from sklearn.mixture import GaussianMixture  # noqa: E402

from ds_intern.config import PROCESSED_DATA_DIR, PROJECT_ROOT  # noqa: E402
from eda import charts  # noqa: E402
from retail.clean import load_clean  # noqa: E402
from retail.features import FEATURES, customer_features, make_preprocessor  # noqa: E402

logger = logging.getLogger(__name__)

K_RANGE = range(2, 11)
SEED = 42
SEGMENTS_PATH = PROCESSED_DATA_DIR / "customer_segments.parquet"
REPORT_PATH = PROJECT_ROOT / "reports" / "day6" / "clustering.md"
TRACKING_URI = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
EXPERIMENT = "customer_segmentation"
PALETTE = [charts.BLUE, charts.ORANGE, "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2",
           "#ec4647"]


def setup_mlflow() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT,
                                 artifact_location=(PROJECT_ROOT / "mlruns").as_uri())
    mlflow.set_experiment(EXPERIMENT)


def kmeans(x: np.ndarray, k: int, seed: int = SEED) -> KMeans:
    return KMeans(n_clusters=k, n_init=20, random_state=seed).fit(x)


def gmm(x: np.ndarray, k: int, seed: int = SEED) -> GaussianMixture:
    return GaussianMixture(n_components=k, covariance_type="full", n_init=5,
                           random_state=seed).fit(x)


def choose_k_table(x: np.ndarray) -> pd.DataFrame:
    rows = []
    for k in K_RANGE:
        km = kmeans(x, k)
        g = gmm(x, k)
        rows.append({"k": k, "inertia": km.inertia_,
                     "silhouette_kmeans": silhouette_score(x, km.labels_, sample_size=4000,
                                                           random_state=SEED),
                     "bic_gmm": g.bic(x)})
    return pd.DataFrame(rows)


def plot_choose_k(t: pd.DataFrame, chosen: int) -> plt.Figure:
    charts.apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, col, title in [(axes[0], "inertia", "Elbow: K-Means inertia (lower = tighter)"),
                           (axes[1], "silhouette_kmeans", "Silhouette (higher = better separated)"),
                           (axes[2], "bic_gmm", "Gaussian Mixture BIC (lower = better)")]:
        ax.plot(t["k"], t[col], color=charts.BLUE, marker="o", linewidth=2)
        ax.axvline(chosen, color=charts.ORANGE, linewidth=1.5)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("k (number of segments)")
    fig.suptitle(f"Choosing the number of segments (chosen k = {chosen})", x=0.01, ha="left",
                 fontsize=13, fontweight="bold", color=charts.INK)
    fig.tight_layout()
    return fig


def plot_pca(x: np.ndarray, labels: np.ndarray, title: str) -> plt.Figure:
    charts.apply_style()
    pca = PCA(n_components=2, random_state=SEED).fit(x)
    xy = pca.transform(x)
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    for c in np.unique(labels):
        pts = xy[labels == c]
        ax.scatter(pts[:, 0], pts[:, 1], s=6, alpha=0.5, color=PALETTE[int(c) % len(PALETTE)],
                   label=f"cluster {c} (n={len(pts):,})")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%} of variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%} of variance)")
    ax.set_title(title)
    ax.legend(markerscale=3, fontsize=9, loc="best")
    fig.tight_layout()
    return fig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Cluster customers.")
    parser.add_argument("--k", type=int, default=None, help="force k (default: chosen below)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s - %(message)s")
    for noisy in ("mlflow", "alembic"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    setup_mlflow()

    sales, returns = load_clean()
    f = customer_features(sales, returns)
    x = make_preprocessor().fit_transform(f)
    table = choose_k_table(x)
    logger.info("\n%s", table.round(3).to_string(index=False))
    if args.k is None:
        raise SystemExit("Look at the table above, then rerun with --k <chosen k>")
    k = args.k

    km, g = kmeans(x, k), gmm(x, k)
    km_labels, g_labels = km.labels_, g.predict(x)
    ari = adjusted_rand_score(km_labels, g_labels)
    sil = {"kmeans": silhouette_score(x, km_labels, sample_size=4000, random_state=SEED),
           "gmm": silhouette_score(x, g_labels, sample_size=4000, random_state=SEED)}
    gmm_conf = g.predict_proba(x).max(axis=1)

    figures = {"day6_choose_k.png": plot_choose_k(table, k),
               "day6_pca_kmeans.png": plot_pca(x, km_labels, f"K-Means, k = {k} (PCA 2D)"),
               "day6_pca_gmm.png": plot_pca(x, g_labels, f"Gaussian Mixture, k = {k} (PCA 2D)")}
    with mlflow.start_run(run_name=f"kmeans_vs_gmm_k{k}"):
        mlflow.log_params({"k": k, "features": ",".join(FEATURES), "customers": len(f),
                           "kmeans_n_init": 20, "gmm_covariance": "full"})
        mlflow.log_metrics({"silhouette_kmeans": sil["kmeans"], "silhouette_gmm": sil["gmm"],
                            "ari_kmeans_vs_gmm": ari, "inertia": km.inertia_,
                            "gmm_mean_max_probability": float(gmm_conf.mean())})
        for name, fig in figures.items():
            fig.savefig(charts.FIGURE_DIR / name, bbox_inches="tight")
            mlflow.log_figure(fig, f"plots/{name}")
            plt.close(fig)

    segments = f.assign(cluster_kmeans=km_labels, cluster_gmm=g_labels)
    segments.to_parquet(SEGMENTS_PATH)
    sizes = pd.Series(km_labels).value_counts().sort_index()
    lines = [
        "# Day 6 - Clustering customers",
        "",
        f"{len(f):,} customers, {len(FEATURES)} features (log1p where skewed, standardised). "
        "Code: `src/retail/cluster.py`. Runs are logged in MLflow (experiment "
        f"`{EXPERIMENT}`).",
        "",
        "## Choosing k",
        "",
        "| k | K-Means inertia | Silhouette (K-Means) | GMM BIC |",
        "|---:|---:|---:|---:|",
        *[f"| {r.k} | {r.inertia:,.0f} | {r.silhouette_kmeans:.3f} | {r.bic_gmm:,.0f} |"
          for r in table.itertuples()],
        "",
        "![Choosing k](../figures/day6_choose_k.png)",
        "",
        f"## K-Means vs Gaussian Mixture (k = {k})",
        "",
        "| | K-Means | Gaussian Mixture |",
        "|---|---:|---:|",
        f"| Silhouette | {sil['kmeans']:.3f} | {sil['gmm']:.3f} |",
        f"| Smallest / largest segment | {sizes.min():,} / {sizes.max():,} "
        f"| {pd.Series(g_labels).value_counts().min():,} / "
        f"{pd.Series(g_labels).value_counts().max():,} |",
        f"| Agreement between the two (Adjusted Rand Index) | {ari:.2f} | |",
        f"| GMM: mean probability of the assigned segment | | {gmm_conf.mean():.2f} |",
        "",
        "![K-Means](../figures/day6_pca_kmeans.png)",
        "",
        "![GMM](../figures/day6_pca_gmm.png)",
        "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    logger.info("k=%d silhouette kmeans %.3f gmm %.3f ARI %.2f sizes %s", k, sil["kmeans"],
                sil["gmm"], ari, sizes.to_dict())
    return 0


if __name__ == "__main__":
    sys.exit(main())
