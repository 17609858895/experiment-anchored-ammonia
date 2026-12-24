"""Within-site contrast-anchored boosting.

Pooled squared loss on log emission decomposes, for site s (study x crop x year x climate/soil),
    sum_i (r_i)^2 = sum_s n_s * rbar_s^2  +  sum_s sum_{i in s} (r_i - rbar_s)^2
                    (between-site level)     (within-site experimental contrasts)
Between-site levels mix confounding and unrecorded study offsets (measurement method), whereas
within-site differences come from randomized plots. The anchored objective re-weights them:
    L_lambda = sum_i r_i^2 + lambda * sum_s sum_{i in s} (r_i - rbar_s)^2
lambda = 0 is the pooled black box used in global NH3 inventories; lambda -> inf approaches a
fixed-effects (within) learner for contrasts while the first term still learns absolute levels.

Two learners share the objective:
  * AnchorXGB : f(x) unrestricted (all predictors incl. N rate)
  * AnchorDR  : f = a(z) + b(z) * log(N/N0), b = exp(c) > 0 (dose-response structured, monotone)
"""
from __future__ import annotations

import numpy as np
import xgboost as xgb

N0 = 180.0


def _site_stats(site):
    codes, inv = np.unique(site, return_inverse=True)
    n_s = np.bincount(inv).astype(float)
    return inv, n_s


def _within(r, inv, n_s):
    rbar = np.bincount(inv, weights=r) / n_s
    return r - rbar[inv]


class AnchorXGB:
    def __init__(self, lam=3.0, n_estimators=700, learning_rate=0.03, max_depth=5, subsample=0.8,
                 colsample_bytree=0.8, min_child_weight=3, reg_lambda=2.0, monotone_N=None, seed=0, nthread=1):
        self.lam = lam
        self.prm = dict(eta=learning_rate, max_depth=max_depth, subsample=subsample, colsample_bytree=colsample_bytree,
                        min_child_weight=min_child_weight, reg_lambda=reg_lambda, seed=seed, nthread=nthread,
                        tree_method="hist", disable_default_eval_metric=1)
        if monotone_N is not None:
            self.prm["monotone_constraints"] = monotone_N
        self.n_estimators = n_estimators

    def fit(self, X, y, site):
        inv, n_s = _site_stats(site)
        lam = self.lam
        hw = 1.0 + lam * (1.0 - 1.0 / n_s[inv])

        def obj(pred, d):
            r = y - pred
            g = -r - lam * _within(r, inv, n_s)
            return g, hw

        self.base_ = float(np.mean(y))
        d = xgb.DMatrix(X, label=y, base_margin=np.full(len(y), self.base_))
        self.booster = xgb.train(self.prm, d, self.n_estimators, obj=obj)
        return self

    def predict(self, X):
        return self.booster.predict(xgb.DMatrix(X, base_margin=np.full(len(X), self.base_)), output_margin=True)


class AnchorDR:
    def __init__(self, lam=3.0, n_estimators=600, learning_rate=0.03, max_depth=4, subsample=0.8,
                 colsample_bytree=0.8, min_child_weight=3, reg_lambda=2.0, prior_lambda=0.05, b0=0.88,
                 seed=0, nthread=1):
        self.lam, self.prior_lambda, self.c0 = lam, prior_lambda, np.log(b0)
        self.prm = dict(eta=learning_rate, max_depth=max_depth, subsample=subsample, colsample_bytree=colsample_bytree,
                        min_child_weight=min_child_weight, reg_lambda=reg_lambda, seed=seed, nthread=nthread,
                        tree_method="hist", multi_strategy="one_output_per_tree", num_target=2,
                        disable_default_eval_metric=1)
        self.n_estimators = n_estimators

    def fit(self, Z, logN, y, site):
        u = logN - np.log(N0)
        inv, n_s = _site_stats(site)
        lam, plam, c0 = self.lam, self.prior_lambda, self.c0
        wfac = 1.0 + lam * (1.0 - 1.0 / n_s[inv])

        def obj(P, d):
            a, c = P[:, 0], P[:, 1]
            b = np.exp(c)
            r = y - a - b * u
            q = r + lam * _within(r, inv, n_s)          # anchored residual
            g = np.empty_like(P)
            h = np.empty_like(P)
            g[:, 0], h[:, 0] = -q, wfac
            g[:, 1] = -q * u * b + plam * (c - c0)
            h[:, 1] = wfac * (u * b) ** 2 + plam + 1e-6
            return g, h

        self.ymean = float(np.mean(y))
        margin = np.c_[np.full(len(y), self.ymean), np.full(len(y), c0)]
        d = xgb.DMatrix(Z, label=np.c_[y, y], base_margin=margin)
        self.booster = xgb.train(self.prm, d, self.n_estimators, obj=obj)
        return self

    def params_(self, Z):
        margin = np.c_[np.full(len(Z), self.ymean), np.full(len(Z), self.c0)]
        P = self.booster.predict(xgb.DMatrix(Z, base_margin=margin), output_margin=True)
        return P[:, 0], np.exp(P[:, 1])

    def predict(self, Z, logN):
        a, b = self.params_(Z)
        return a + b * (logN - np.log(N0))
