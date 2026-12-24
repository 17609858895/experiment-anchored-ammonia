"""Dose-response-structured gradient boosting (DR-XGB).

log E(N, z) = a(z) + b(z) * log(N / N0),   b(z) = exp(c(z)) > 0
a(z): log emission at reference rate N0 (site/management baseline)
b(z): site-specific NH3-N elasticity to N rate (b>1: super-linear response)
Both parameter functions are boosted trees on z (all predictors except N rate),
fitted jointly with a custom two-output objective and a shrinkage prior on c toward
the pooled within-study elasticity. Monotonicity in N is guaranteed by construction,
and the marginal emission factor is dE/dN = b(z) * E / N.
"""
from __future__ import annotations

import numpy as np
import xgboost as xgb

N0 = 180.0


class DRXGB:
    def __init__(self, n_estimators=600, learning_rate=0.03, max_depth=4, subsample=0.8,
                 colsample_bytree=0.8, min_child_weight=3, reg_lambda=2.0, prior_lambda=0.05,
                 b0=0.88, seed=0, nthread=1):
        self.p = dict(n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth,
                      subsample=subsample, colsample_bytree=colsample_bytree,
                      min_child_weight=min_child_weight, reg_lambda=reg_lambda, seed=seed, nthread=nthread)
        self.prior_lambda = prior_lambda
        self.c0 = np.log(b0)

    def _obj(self, u):
        lam, c0 = self.prior_lambda, self.c0

        def obj(predt, dtrain):
            y = dtrain.get_label().reshape(predt.shape)[:, 0]
            a, c = predt[:, 0], predt[:, 1]
            b = np.exp(c)
            r = y - a - b * u
            g = np.empty_like(predt)
            h = np.empty_like(predt)
            g[:, 0] = -r
            h[:, 0] = 1.0
            g[:, 1] = -r * u * b + lam * (c - c0)
            h[:, 1] = (u * b) ** 2 + lam + 1e-6
            return g, h

        return obj

    def fit(self, Z, logN, y):
        u = logN - np.log(N0)
        lab = np.c_[y, y]
        margin = np.c_[np.full(len(y), y.mean()), np.full(len(y), self.c0)]
        d = xgb.DMatrix(Z, label=lab, base_margin=margin)
        params = {k: v for k, v in self.p.items() if k != "n_estimators"}
        params.update(tree_method="hist", multi_strategy="one_output_per_tree", disable_default_eval_metric=1,
                      num_target=2, eta=params.pop("learning_rate"))
        self.booster = xgb.train(params, d, num_boost_round=self.p["n_estimators"], obj=self._obj(u))
        self.ymean = y.mean()
        return self

    def params_(self, Z):
        margin = np.c_[np.full(len(Z), self.ymean), np.full(len(Z), self.c0)]
        P = self.booster.predict(xgb.DMatrix(Z, base_margin=margin), output_margin=True)
        return P[:, 0], np.exp(P[:, 1])

    def predict(self, Z, logN):
        a, b = self.params_(Z)
        return a + b * (logN - np.log(N0))
