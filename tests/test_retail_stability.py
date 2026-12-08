import numpy as np
import pandas as pd

from retail.features import FEATURES
from retail.stability import bootstrap_ari


def test_bootstrap_ari_is_high_for_clearly_separated_groups():
    rng = np.random.default_rng(0)
    groups = []
    for level in (1.0, 10.0, 100.0):           # three very different customer types
        g = pd.DataFrame({c: rng.normal(level, level * 0.05, 60).clip(0.01) for c in FEATURES})
        g["return_rate"] = 0.0
        groups.append(g)
    f = pd.concat(groups, ignore_index=True)
    scores = bootstrap_ari(f, k=3, n_boot=5)
    assert scores.min() > 0.9
