import pandas as pd

from retail.segments import name_segments


def test_names_follow_rules_not_cluster_numbers():
    profile = pd.DataFrame({
        "return_rate":  [0.0, 0.6, 0.0, 0.0, 0.0],
        "monetary":     [200, 600, 4000, 1000, 600],
        "tenure_days":  [470, 480, 670, 600, 110],
        "recency_days": [400, 190, 20, 240, 30],
    }, index=[7, 3, 0, 9, 4])                     # arbitrary cluster ids
    names = name_segments(profile)
    assert names == {3: "Serial Returners", 0: "Champions", 4: "New Customers",
                     7: "Hibernating", 9: "At Risk"}
