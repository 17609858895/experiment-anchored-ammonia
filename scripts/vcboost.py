"""Experiment-anchored varying-coefficient boosting with study random effects (EA-VCBoost).

Model (log scale, observation i in study s):
    log E_i = mu_s + a(z_i) + b(z_i) * u_i + sum_k tau_k(z_i) * M_ik + eps_i
      z  : site context (crop, climate, soil)          -> what the coefficient functions see
      u  : log(N / 180)                                -> b(z) = exp(c(z)) > 0, N-rate elasticity
      M  : management contrasts vs. reference practice  (urea, surface, CT, single application)
      tau_k(z): conditional management effect (log-ratio) for practice k
      mu_s: study random effect (measurement method, unrecorded site factors), BLUP-shrunk,
            set to 0 for unseen studies.
Each coefficient function is a separate Newton-boosted tree ensemble; management never enters
z, so tau_k is identified by within-study contrasts once mu_s absorbs between-study offsets.
Ablations: random_effects=False (no mu_s); structured=False not here (see black-box baselines).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor

N0 = 180.0
FERT_LEVELS = ["CRF", "UI", "NI", "DI", "Manure", "AN", "Others"]
HEADS = ["a", "c"] + [f"tau_{f}" for f in FERT_LEVELS] + ["tau_DPM", "tau_Mix", "tau_NT", "tau_Split"]


def management_matrix(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    u = np.log(df["Nrate"].values / N0)
    cols = [(df["Fert"] == f).astype(float).values for f in FERT_LEVELS]
    cols += [(df["Place"] == "DPM").astype(float).values, (df["Place"] == "Mix").astype(float).values,
             (df["Till"] == "NT").astype(float).values, np.log(df["Split"].values)]
    return u, np.column_stack(cols)


def context_matrix(df: pd.DataFrame) -> np.ndarray:
    X = pd.DataFrame({
        "Water": np.log1p(df["Water"]), "Tem": df["Tem"], "SOC": np.log1p(df["SOC"]),
        "TN": np.log1p(df["TN"]), "pH": df["pH"], "BD": df["BD"], "Clay": df["Clay"],
        "CEC": np.log1p(df["CEC"]),
        "Rice": (df["Crop"] == "Rice").astype(float), "Wheat": (df["Crop"] == "Wheat").astype(float),
    })
    return X.values


CONTEXT_NAMES = ["Water", "Tem", "SOC", "TN", "pH", "BD", "Clay", "CEC", "Rice", "Wheat"]


class EAVCBoost:
    def __init__(self, n_rounds=500, lr_a=0.05, lr_coef=0.03, depth_a=4, depth_coef=3,
                 min_leaf=15, subsample=0.8, lam_c=0.05, lam_tau=0.025, b0=0.88,
                 random_effects=True, re_every=25, seed=0):
        self.__dict__.update(locals())
        del self.__dict__["self"]

    # ------------------------------------------------------------------ helpers
    def _eval_heads(self, Z, upto=None):
        F = np.tile(self.init_, (len(Z), 1))
        for trees in self.trees_[:upto]:
            for k, t, lr in trees:
                F[:, k] += lr * t.predict(Z)
        return F

    @staticmethod
    def _combine(F, u, M):
        return F[:, 0] + np.exp(F[:, 1]) * u + np.sum(F[:, 2:] * M, axis=1)

    def _update_re(self, r, groups):
        g = pd.Series(r).groupby(groups)
        n_s, sum_s = g.size(), g.sum()
        within = r - g.transform("mean").values
        sig_e = max(np.sum(within ** 2) / max(len(r) - len(n_s), 1), 1e-4)
        means = sum_s / n_s
        sig_mu = max(np.var(means) - sig_e * np.mean(1.0 / n_s), 1e-4)
        kappa = sig_e / sig_mu
        mu = sum_s / (n_s + kappa)
        self.sig_e_, self.sig_mu_ = sig_e, sig_mu
        return mu

    # ------------------------------------------------------------------ API
    def fit(self, Z, u, M, y, groups, tau_prior=None):
        rng = np.random.default_rng(self.seed)
        n, K = len(y), 2 + M.shape[1]
        self.tau0_ = np.zeros(M.shape[1]) if tau_prior is None else np.asarray(tau_prior)
        self.c0_ = np.log(self.b0)
        self.init_ = np.r_[np.mean(y), self.c0_, self.tau0_]
        F = np.tile(self.init_, (n, 1))
        mu = pd.Series(0.0, index=np.unique(groups))
        mu_i = np.zeros(n)
        self.trees_ = []
        for it in range(self.n_rounds):
            r = y - mu_i - self._combine(F, u, M)
            b = np.exp(F[:, 1])
            idx = rng.random(n) < self.subsample
            round_trees = []
            for k in range(K):
                if k == 0:
                    g, h, lr, depth = -r, np.ones(n), self.lr_a, self.depth_a
                elif k == 1:
                    g = -r * u * b + self.lam_c * (F[:, 1] - self.c0_)
                    h = (u * b) ** 2 + self.lam_c
                    lr, depth = self.lr_coef, self.depth_coef
                else:
                    m = M[:, k - 2]
                    g = -r * m + self.lam_tau * (F[:, k] - self.tau0_[k - 2])
                    h = m ** 2 + self.lam_tau
                    lr, depth = self.lr_coef, self.depth_coef
                t = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=self.min_leaf,
                                          random_state=int(rng.integers(1e9)))
                t.fit(Z[idx], -g[idx] / h[idx], sample_weight=h[idx])
                F[:, k] += lr * t.predict(Z)
                round_trees.append((k, t, lr))
            self.trees_.append(round_trees)
            if self.random_effects and (it + 1) % self.re_every == 0:
                r_fixed = y - self._combine(F, u, M)
                mu = self._update_re(r_fixed, groups)
                mu_i = mu.reindex(groups).values
        self.mu_ = mu
        return self

    def heads(self, Z):
        F = self._eval_heads(Z)
        out = pd.DataFrame(F, columns=HEADS)
        out["b"] = np.exp(out["c"])
        return out

    def predict(self, Z, u, M, groups=None):
        F = self._eval_heads(Z)
        p = self._combine(F, u, M)
        if groups is not None and self.random_effects:
            p = p + self.mu_.reindex(groups).fillna(0.0).values
        return p


def fe_prior(df_tr: pd.DataFrame) -> tuple[float, np.ndarray]:
    """Within-study (study fixed-effects) pooled elasticity and management effects."""
    u, M = management_matrix(df_tr)
    y = df_tr["logE"].values
    g = df_tr["study"].values
    D = np.column_stack([u, M])
    # within transformation (demean by study)
    Dm = D - pd.DataFrame(D).groupby(g).transform("mean").values
    ym = y - pd.Series(y).groupby(g).transform("mean").values
    keep = np.abs(Dm).sum(0) > 1e-9
    beta = np.zeros(D.shape[1])
    beta[keep] = np.linalg.lstsq(Dm[:, keep] + 0.0, ym, rcond=None)[0]
    return float(np.clip(beta[0], 0.2, 2.0)), beta[1:]
