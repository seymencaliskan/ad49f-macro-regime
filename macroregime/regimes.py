"""Regime models, re-fitted on an expanding window.

Both models return, for every month in the training window, the regime that the model fitted at
the decision date assigns to it, using only data up to that date. For the HMM we use FILTERED
probabilities (forward algorithm), never smoothed/Viterbi states, because smoothing uses future
observations.

Labels are re-ordered after every fit by the cluster's average VIX: 0 = calmest, k-1 = stress.
This fixes the 'label switching' problem (cluster ids are arbitrary from one fit to the next).
"""
from __future__ import annotations

import logging
import warnings

import numpy as np
from scipy.special import logsumexp
from scipy.stats import multivariate_normal
from sklearn.cluster import KMeans

logging.getLogger("hmmlearn").setLevel(logging.ERROR)


def _order_by_stress(labels: np.ndarray, Xz: np.ndarray, cols: list[str], k: int) -> np.ndarray:
    if "vix" in cols:
        score = Xz[:, cols.index("vix")]
    elif "credit" in cols:
        score = Xz[:, cols.index("credit")]
    else:
        score = Xz.mean(axis=1)
    means = np.array([score[labels == j].mean() if (labels == j).any() else -np.inf for j in range(k)])
    order = np.argsort(means)                    # old id sorted from calm to stress
    remap = np.empty(k, dtype=int)
    remap[order] = np.arange(k)
    return remap[labels]


def fit_kmeans(Xz: np.ndarray, k: int, seed: int) -> np.ndarray:
    km = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(Xz)
    return km.labels_


def hmm_filtered_probs(model, X: np.ndarray) -> np.ndarray:
    """P(state_t | x_1..x_t) for every t via the forward algorithm (no future information)."""
    k = model.n_components
    covs = model.covars_  # full matrices for every covariance_type in hmmlearn >= 0.3
    loglik = np.column_stack([
        multivariate_normal(mean=model.means_[j], cov=covs[j], allow_singular=True).logpdf(X)
        for j in range(k)
    ])
    log_A = np.log(model.transmat_ + 1e-300)
    log_alpha = np.empty_like(loglik)
    log_alpha[0] = np.log(model.startprob_ + 1e-300) + loglik[0]
    log_alpha[0] -= logsumexp(log_alpha[0])
    for t in range(1, len(X)):
        log_alpha[t] = logsumexp(log_alpha[t - 1][:, None] + log_A, axis=0) + loglik[t]
        log_alpha[t] -= logsumexp(log_alpha[t])
    return np.exp(log_alpha)


def persistent_path(probs: np.ndarray, threshold: float) -> np.ndarray:
    """Regime path that only moves to a new regime when its filtered probability >= threshold.
    Uses only probs[0..t] for step t, so it adds no look-ahead."""
    path = np.empty(len(probs), dtype=int)
    path[0] = probs[0].argmax()
    for t in range(1, len(probs)):
        cand = probs[t].argmax()
        path[t] = cand if cand == path[t - 1] or probs[t, cand] >= threshold else path[t - 1]
    return path


def fit_hmm(Xz: np.ndarray, k: int, seed: int, restarts: int = 3, cov: str = "full",
            persistence: float = 0.0) -> np.ndarray:
    from hmmlearn.hmm import GaussianHMM
    best, best_ll = None, -np.inf
    for r in range(max(restarts, 1) + 5):
        if r >= restarts and best is not None:
            break                      # extra seeds are only used if every requested restart failed
        m = GaussianHMM(n_components=k, covariance_type=cov, n_iter=200, random_state=seed + r,
                        min_covar=1e-3)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                m.fit(Xz)
            except (ValueError, np.linalg.LinAlgError):
                continue
            # a state that is never left/visited gets an all-zero transition row: make it uniform
            A = m.transmat_.copy()
            bad = A.sum(axis=1) <= 0
            if bad.any():
                A[bad] = 1.0 / k
                m.transmat_ = A
            try:
                ll = m.score(Xz)
            except (ValueError, np.linalg.LinAlgError):
                continue
        if ll > best_ll:
            best, best_ll = m, ll
    if best is None:
        raise RuntimeError("HMM failed to fit")
    probs = hmm_filtered_probs(best, Xz)
    return persistent_path(probs, persistence) if persistence > 0 else probs.argmax(axis=1)


def fit_regimes(Xz: np.ndarray, cols: list[str], model: str, k: int, seed: int,
                restarts: int = 3, persistence: float = 0.0) -> np.ndarray:
    if model == "kmeans":
        labels = fit_kmeans(Xz, k, seed)
    elif model == "hmm":
        labels = fit_hmm(Xz, k, seed, restarts, persistence=persistence)
    else:
        raise ValueError(model)
    return _order_by_stress(labels, Xz, cols, k)
