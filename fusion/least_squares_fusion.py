# -*- coding: utf-8 -*-
"""Least-squares decision fusion (Fig. 3 / Sec. 3.4 of the paper).

REFERENCE IMPLEMENTATION. The experiments with ensembles of decision trees reported in the paper were
run with code from an earlier project that is not part of this release; this file re-implements the
method described in the paper so that it can be applied to the decisions of any seven modality-subset
classifiers (V, A, T, VA, VT, AT, VAT). It has not been used to produce the numbers in the paper's tables.

Method: stack the decisions of the J classifiers on the training set as columns of P (N x J) and solve
    w* = argmin_w ||P w - y||^2 + lam * ||w||^2 = (P^T P + lam I)^-1 P^T y
(lam = 0 gives the plain least-squares solution of the paper). At test time the decisions of the same
classifiers are concatenated and multiplied by the fixed w*.
"""
import numpy as np

SUBSETS = ["V", "A", "T", "VA", "VT", "AT", "VAT"]


class LeastSquaresFusion:
    def __init__(self, ridge=0.0):
        self.ridge = ridge
        self.w_ = None

    def fit(self, decisions, y):
        """decisions: list of J arrays (N,) or (N, C) with scores/probabilities of the positive class
        for each modality subset; y: (N,) or (N, C) binary targets (0/1)."""
        P = self._stack(decisions)                      # (N, J) or (N, J, C)
        y = np.asarray(y, dtype=float)
        if P.ndim == 2:                                  # single binary output
            self.w_ = self._solve(P, y)
        else:                                            # one weight vector per class
            self.w_ = np.stack([self._solve(P[:, :, c], y[:, c]) for c in range(P.shape[2])], axis=1)
        return self

    def predict_score(self, decisions):
        P = self._stack(decisions)
        if P.ndim == 2:
            return P @ self.w_
        return np.einsum("njc,jc->nc", P, self.w_)

    def predict(self, decisions, threshold=0.5):
        return (self.predict_score(decisions) > threshold).astype(int)

    def _solve(self, P, y):
        J = P.shape[1]
        return np.linalg.solve(P.T @ P + self.ridge * np.eye(J), P.T @ y)

    @staticmethod
    def _stack(decisions):
        return np.stack([np.asarray(d, dtype=float) for d in decisions], axis=1)


if __name__ == "__main__":
    # Self-test on synthetic data: seven noisy classifiers of increasing quality.
    rng = np.random.default_rng(0)
    N = 4000
    noise = [0.9, 0.8, 0.5, 0.7, 0.45, 0.4, 0.3]
    make = lambda y, n: np.clip(y + rng.normal(0, n, len(y)), -1, 2) * 0.5 + 0.25
    y_tr, y_te = rng.integers(0, 2, N), rng.integers(0, 2, N)
    train = [make(y_tr, n) for n in noise]
    test = [make(y_te, n) for n in noise]
    fusion = LeastSquaresFusion().fit(train, y_tr)
    single = {s: round(float(((d > 0.5) == y_te).mean()), 3) for s, d in zip(SUBSETS, test)}
    print("single decisions:", single)
    print("LS fusion       :", round(float((fusion.predict(test) == y_te).mean()), 3), "weights:", np.round(fusion.w_, 2))
