# Day 6 - Clustering customers

5,852 customers, 7 features (log1p where skewed, standardised). Code: `src/retail/cluster.py`. Runs are logged in MLflow (experiment `customer_segmentation`).

## Choosing k

| k | K-Means inertia | Silhouette (K-Means) | GMM BIC |
|---:|---:|---:|---:|
| 2 | 28,127 | 0.291 | 55,023 |
| 3 | 24,071 | 0.257 | 18,544 |
| 4 | 20,159 | 0.274 | 5,155 |
| 5 | 17,283 | 0.241 | -4,991 |
| 6 | 15,814 | 0.212 | -19,757 |
| 7 | 14,721 | 0.207 | -20,773 |
| 8 | 13,851 | 0.207 | -31,860 |
| 9 | 13,131 | 0.194 | -36,961 |
| 10 | 12,537 | 0.195 | -40,083 |

![Choosing k](../figures/day6_choose_k.png)

## K-Means vs Gaussian Mixture (k = 5)

| | K-Means | Gaussian Mixture |
|---|---:|---:|
| Silhouette | 0.241 | 0.079 |
| Smallest / largest segment | 117 / 1,800 | 638 / 2,078 |
| Agreement between the two (Adjusted Rand Index) | 0.26 | |
| GMM: mean probability of the assigned segment | | 0.99 |

![K-Means](../figures/day6_pca_kmeans.png)

![GMM](../figures/day6_pca_gmm.png)
