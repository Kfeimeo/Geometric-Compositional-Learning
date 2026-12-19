"""Symbol classifier: class-conditional Gaussian mixture over the explicit
geometric feature vector (generative, closed-form / EM-style estimation).

    p(x | class c) = sum_k  pi_ck  N(x ; mu_ck, Sigma)
    Sigma = pooled within-component covariance, shrunk towards its diagonal

Components (sub-classes) are found by k-means per class (they capture
discrete writing variants: stroke count / order / direction).  With a shared
covariance the log-density is *linear* in x after expansion -> an
interpretable linear scoring function per component.  No hidden layers, no
learned embedding.  A special class ``JUNK`` models non-symbol stroke groups
and is used by the segmenter.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

JUNK = "<junk>"


def _kmeans(X, k, rng, iters=12):
    if k <= 1 or len(X) <= k:
        return np.zeros(len(X), int), X.mean(0, keepdims=True)
    C = X[rng.choice(len(X), k, replace=False)].copy()
    for _ in range(iters):
        d = ((X ** 2).sum(1)[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None])
        a = d.argmin(1)
        for j in range(k):
            m = a == j
            if m.any():
                C[j] = X[m].mean(0)
    return a, C


@dataclass
class GaussianMixtureClassifier:
    per_component: int = 60        # target samples per component
    max_components: int = 12
    junk_components: int = 48
    shrink: float = 0.15
    seed: int = 0
    classes: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    def fit(self, X: np.ndarray, y: list):
        rng = np.random.default_rng(self.seed)
        self.mean_ = X.mean(0)
        self.std_ = X.std(0) + 1e-3
        Z = (X - self.mean_) / self.std_
        y = np.asarray(y)
        self.classes = sorted(set(y.tolist()))
        mus, owner, logpi, resid = [], [], [], []
        for ci, c in enumerate(self.classes):
            Zc = Z[y == c]
            kmax = self.junk_components if c == JUNK else self.max_components
            k = int(np.clip(len(Zc) // self.per_component, 1, kmax))
            a, C = _kmeans(Zc, k, rng)
            for j in range(len(C)):
                m = a == j
                if not m.any():
                    continue
                mus.append(Zc[m].mean(0))
                owner.append(ci)
                logpi.append(np.log(m.sum() / len(Z)))
                resid.append(Zc[m] - mus[-1])
        R = np.concatenate(resid)
        S = R.T @ R / len(R)
        S = (1 - self.shrink) * S + self.shrink * np.diag(np.diag(S)) + 1e-4 * np.eye(S.shape[0])
        self.mu_ = np.stack(mus)
        self.owner_ = np.array(owner)
        self.logpi_ = np.array(logpi)
        self.P_ = np.linalg.inv(S)
        # linear form:  score_k(z) = w_k . z + b_k   (+ common quadratic term)
        self.W_ = self.mu_ @ self.P_
        self.b_ = -0.5 * np.einsum("ij,ij->i", self.W_, self.mu_) + self.logpi_
        self.stats = {"n_components": len(mus), "n_classes": len(self.classes), "dim": X.shape[1]}
        return self

    def component_scores(self, X):
        Z = (np.atleast_2d(X) - self.mean_) / self.std_
        return Z @ self.W_.T + self.b_

    def log_joint(self, X) -> np.ndarray:
        """log p(x, c) up to a class-independent term, shape (n, n_classes)."""
        s = self.component_scores(X)
        out = np.full((s.shape[0], len(self.classes)), -np.inf)
        m = s.max(1, keepdims=True)
        e = np.exp(s - m)
        acc = np.zeros_like(out)
        np.add.at(acc.T, self.owner_, e.T)
        with np.errstate(divide="ignore"):
            out = np.log(acc) + m
        return out

    def log_posterior(self, X) -> np.ndarray:
        lj = self.log_joint(X)
        m = lj.max(1, keepdims=True)
        return lj - (m + np.log(np.exp(lj - m).sum(1, keepdims=True)))

    def predict(self, X, exclude_junk=True):
        lp = self.log_posterior(X)
        if exclude_junk and JUNK in self.classes:
            lp = lp.copy()
            lp[:, self.classes.index(JUNK)] = -np.inf
        return [self.classes[i] for i in lp.argmax(1)]

    def explain(self, x, cls: str, top: int = 8) -> list:
        """Per-feature contribution to the best component of ``cls`` versus
        the best competing component (linear score decomposition)."""
        from .features import FEATURE_NAMES
        z = (x - self.mean_) / self.std_
        s = self.component_scores(x)[0]
        ci = self.classes.index(cls)
        own = np.where(self.owner_ == ci)[0]
        k = own[np.argmax(s[own])]
        other = np.where(self.owner_ != ci)[0]
        k2 = other[np.argmax(s[other])]
        contrib = (self.W_[k] - self.W_[k2]) * z
        order = np.argsort(-np.abs(contrib))[:top]
        return [(FEATURE_NAMES[i], float(contrib[i])) for i in order] + \
               [("<bias>", float(self.b_[k] - self.b_[k2])), ("<vs>", self.classes[self.owner_[k2]])]
