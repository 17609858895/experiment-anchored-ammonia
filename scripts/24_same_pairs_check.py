"""Random versus study-held-out folds of the replicated random forest on the same within-study pairs.

Under random folds a pair can only be scored when both plots fall in the same test fold, so the random-fold score
uses fewer pairs. This check scores both fold types on exactly those pairs. Output: results/robust_same_pairs.csv
"""
import numpy as np
import pandas as pd

from common import RESULTS

X = pd.read_csv(RESULTS / "xu_rf_replication_pair_effects.csv")
KEY = ["study", "idx_c", "idx_t", "treatment", "seed"]


def recovery(d):
    m = d.groupby("treatment")[["lnRR", "pred_swap"]].mean()
    return float((m.pred_swap * m.lnRR).sum() / (m.lnRR ** 2).sum())


rnd, grp = X[X.regime == "random"], X[X.regime == "grouped"]
same = grp.merge(rnd[KEY], on=KEY)
rows = []
for name, d in [("random folds", rnd), ("study-held-out folds, same pairs", same), ("study-held-out folds, all pairs", grp)]:
    rows.append({"folds": name, "pairs_all_repeats": len(d), "studies": d.study.nunique(),
                 "recovery_mean_of_repeats": np.mean([recovery(q) for _, q in d.groupby("seed")]),
                 "recovery_pooled": recovery(d)})
pd.DataFrame(rows).to_csv(RESULTS / "robust_same_pairs.csv", index=False)
print(pd.DataFrame(rows).round(3).to_string())
