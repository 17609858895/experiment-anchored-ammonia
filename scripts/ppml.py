"""Within-site Poisson pseudo-maximum likelihood for practice effects on the emission scale.

E_i = exp(a_site + d_i' b) with one free level per site. The first-order conditions compare summed emission within sites, so
exp(b) is a ratio of mean emissions rather than a geometric mean of ratios. Observation weights sum to one in every site.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def fit(X, y, site, ridge=1e-3, n_iter=100, tol=1e-8, weight=None):
    s = pd.factorize(site)[0]
    n = s.max() + 1
    v = np.ones(len(s)) if weight is None else np.asarray(weight, float)
    w = v / np.bincount(s, v, n)[s]
    Y = np.bincount(s, y * w, n)
    scale, b = Y.mean(), np.zeros(X.shape[1])

    def loss(b):
        e = X @ b
        m = np.full(n, -np.inf)
        np.maximum.at(m, s, e)
        lse = m + np.log(np.bincount(s, w * np.exp(e - m[s]), n))
        return ((y * w * e).sum() - (Y * lse).sum()) / scale - ridge * (b @ b) / 2

    f = loss(b)
    for _ in range(n_iter):
        e = X @ b
        m = np.full(n, -np.inf)
        np.maximum.at(m, s, e)
        p = w * np.exp(e - m[s])
        p /= np.bincount(s, p, n)[s]
        xb = np.stack([np.bincount(s, p * X[:, k], n) for k in range(X.shape[1])], 1)
        Z = X - xb[s]
        mu = p * Y[s]
        g = X.T @ (y * w - mu) / scale - ridge * b
        H = (Z * mu[:, None]).T @ Z / scale + ridge * np.eye(len(b))
        step, t = np.linalg.solve(H, g), 1.0
        while t > 1e-6 and loss(b + t * step) < f:
            t /= 2
        b = b + t * step
        f_new = loss(b)
        if abs(f_new - f) < tol * 1e-3 and np.abs(t * step).max() < 1e-6:
            break
        f = f_new
    return b
