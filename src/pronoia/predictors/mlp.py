"""Neural rung of the capacity ladder: a multi-layer perceptron in plain NumPy.

Latency head: quantiles of log-latency, built as a first quantile plus softplus increments, so
they never cross; trained on the pinball loss (quantiles are equivariant under the monotone
log, so exponentiating gives latency quantiles). Categorical head: softmax, cross-entropy.
Inputs are standardised; missing values become zero plus a missing-indicator column; the
request class is one-hot encoded. Training uses Adam with early stopping on a held-out tenth.
"""
from __future__ import annotations

import math
from typing import Hashable, Sequence

import numpy as np


def _softplus(x):
    return np.logaddexp(0.0, x)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


class _Inputs:
    def fit(self, X: np.ndarray, groups: Sequence[str]) -> "_Inputs":
        X = np.asarray(X, dtype=float).reshape(len(groups), -1)
        with np.errstate(all="ignore"):
            self.mean = np.nan_to_num(np.nanmean(X, axis=0)) if X.size else np.zeros(X.shape[1])
            std = np.nanstd(X, axis=0) if X.size else np.ones(X.shape[1])
        self.std = np.where(np.isfinite(std) & (std > 1e-12), std, 1.0)
        self.missing = np.where(np.isnan(X).any(axis=0))[0]
        self.codes = {g: i for i, g in enumerate(sorted(set(groups)))}
        return self

    def transform(self, X: np.ndarray, groups: Sequence[str]) -> np.ndarray:
        X = np.asarray(X, dtype=float).reshape(len(groups), -1)
        Z = np.clip((X - self.mean) / self.std, -10.0, 10.0)
        indicators = np.isnan(X[:, self.missing]).astype(float)
        Z = np.nan_to_num(Z, nan=0.0)
        onehot = np.zeros((len(groups), len(self.codes)))
        for i, g in enumerate(groups):
            if g in self.codes:
                onehot[i, self.codes[g]] = 1.0
        return np.hstack([Z, indicators, onehot])


class _Net:
    """Fully connected ReLU network with Adam; ``grad_fn(out, idx)`` returns dLoss/dout."""

    def __init__(self, n_in: int, n_out: int, hidden: tuple[int, ...], seed: int, out_bias: np.ndarray):
        rng = np.random.default_rng(seed)
        sizes = (n_in, *hidden, n_out)
        self.W = [rng.normal(0.0, math.sqrt(2.0 / a), size=(a, b)) for a, b in zip(sizes, sizes[1:])]
        self.W[-1] *= 0.1
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.b[-1] = np.asarray(out_bias, dtype=float).copy()
        self.rng = rng

    def forward(self, X: np.ndarray, keep: bool = False):
        acts = [X]
        h = X
        for k, (W, b) in enumerate(zip(self.W, self.b)):
            h = h @ W + b
            if k < len(self.W) - 1:
                h = np.maximum(h, 0.0)
            acts.append(h)
        return (h, acts) if keep else h

    def train(self, Z, loss_fn, grad_fn, *, epochs, batch, lr, weight_decay, max_steps, patience=10):
        n = len(Z)
        order = self.rng.permutation(n)
        n_val = max(1, n // 10) if n >= 50 else 0
        val, tr = order[:n_val], order[n_val:]
        steps_per_epoch = max(1, math.ceil(len(tr) / batch))
        epochs = max(1, min(epochs, max_steps // steps_per_epoch))
        m = [np.zeros_like(p) for p in self.W + self.b]
        v = [np.zeros_like(p) for p in self.W + self.b]
        t, best, best_params, bad = 0, math.inf, None, 0
        for _ in range(epochs):
            self.rng.shuffle(tr)
            for s in range(0, len(tr), batch):
                idx = tr[s: s + batch]
                out, acts = self.forward(Z[idx], keep=True)
                g = grad_fn(out, idx)
                grads_W, grads_b = [None] * len(self.W), [None] * len(self.b)
                for k in range(len(self.W) - 1, -1, -1):
                    grads_W[k] = acts[k].T @ g + weight_decay * self.W[k]
                    grads_b[k] = g.sum(axis=0)
                    if k:
                        g = (g @ self.W[k].T) * (acts[k] > 0)
                t += 1
                for j, (p, gp) in enumerate(zip(self.W + self.b, grads_W + grads_b)):
                    m[j] = 0.9 * m[j] + 0.1 * gp
                    v[j] = 0.999 * v[j] + 0.001 * gp * gp
                    p -= lr * (m[j] / (1 - 0.9 ** t)) / (np.sqrt(v[j] / (1 - 0.999 ** t)) + 1e-8)
            if n_val:
                score = loss_fn(self.forward(Z[val]), val)
                if score < best - 1e-6:
                    best, bad = score, 0
                    best_params = ([w.copy() for w in self.W], [b.copy() for b in self.b])
                else:
                    bad += 1
                    if bad >= patience:
                        break
        if best_params is not None:
            self.W, self.b = best_params
        return self


class MLPLatency:
    name = "mlp"

    def __init__(self, levels: np.ndarray, hidden: tuple[int, ...] = (64, 64), epochs: int = 100,
                 batch: int = 128, lr: float = 3e-3, weight_decay: float = 1e-4, max_steps: int = 4000,
                 seed: int = 0):
        self.levels = np.asarray(levels, dtype=float)
        self.kw = dict(epochs=epochs, batch=batch, lr=lr, weight_decay=weight_decay, max_steps=max_steps)
        self.hidden, self.seed = hidden, seed

    def _quantiles(self, out: np.ndarray) -> np.ndarray:
        return np.cumsum(np.column_stack([out[:, :1], _softplus(out[:, 1:])]), axis=1)

    def fit(self, X, y, groups, columns):
        y = np.log(np.maximum(np.asarray(y, dtype=float), 1e-6))
        self.mu, self.sd = float(y.mean()), float(y.std()) or 1.0
        t = (y - self.mu) / self.sd
        # Bound predictions to the observed range plus two standard deviations (in log space):
        # fitted on few requests, the network otherwise extrapolates to absurd latencies.
        self.bounds = (float(t.min()) - 2.0, float(t.max()) + 2.0)
        self.inputs = _Inputs().fit(X, groups)
        Z = self.inputs.transform(X, groups)
        q0 = np.quantile(t, self.levels)
        steps = np.maximum(np.diff(q0), 1e-3)
        bias = np.concatenate([[q0[0]], np.log(np.expm1(steps))])
        self.net = _Net(Z.shape[1], len(self.levels), self.hidden, self.seed, bias)
        tau = self.levels[None, :]

        def loss(out, idx):
            u = t[idx, None] - self._quantiles(out)
            return float(np.mean(u * (tau - (u < 0))))

        def grad(out, idx):
            u = t[idx, None] - self._quantiles(out)
            g_q = ((u < 0).astype(float) - tau) / u.size
            tail = np.cumsum(g_q[:, ::-1], axis=1)[:, ::-1]        # sum over k >= j
            g = np.empty_like(out)
            g[:, 0] = tail[:, 0]
            g[:, 1:] = tail[:, 1:] * _sigmoid(out[:, 1:])
            return g

        self.net.train(Z, loss, grad, **self.kw)
        return self

    def predict_quantiles(self, X, groups):
        q = self._quantiles(self.net.forward(self.inputs.transform(X, groups)))
        return np.exp(np.clip(q, *self.bounds) * self.sd + self.mu)


class MLPCategorical:
    name = "mlp"

    def __init__(self, hidden: tuple[int, ...] = (64, 64), epochs: int = 100, batch: int = 128, lr: float = 3e-3,
                 weight_decay: float = 1e-4, max_steps: int = 4000, seed: int = 0):
        self.kw = dict(epochs=epochs, batch=batch, lr=lr, weight_decay=weight_decay, max_steps=max_steps)
        self.hidden, self.seed = hidden, seed

    def fit(self, X, y: Sequence[Hashable], groups, columns):
        y = list(y)
        self.labels = sorted(set(y), key=str)
        if len(self.labels) == 1:
            self.net = None
            return self
        code = {lab: i for i, lab in enumerate(self.labels)}
        Y = np.zeros((len(y), len(self.labels)))
        Y[np.arange(len(y)), [code[v] for v in y]] = 1.0
        self.inputs = _Inputs().fit(X, groups)
        Z = self.inputs.transform(X, groups)
        prior = (Y.sum(axis=0) + 0.5) / (len(y) + 0.5 * len(self.labels))
        self.net = _Net(Z.shape[1], len(self.labels), self.hidden, self.seed, np.log(prior))

        def softmax(out):
            e = np.exp(out - out.max(axis=1, keepdims=True))
            return e / e.sum(axis=1, keepdims=True)

        self._softmax = softmax

        def loss(out, idx):
            return float(-np.mean(np.sum(Y[idx] * np.log(softmax(out) + 1e-12), axis=1)))

        def grad(out, idx):
            return (softmax(out) - Y[idx]) / len(idx)

        self.net.train(Z, loss, grad, **self.kw)
        return self

    def predict_proba(self, X, groups):
        if self.net is None:
            return [{self.labels[0]: 1.0} for _ in groups]
        P = self._softmax(self.net.forward(self.inputs.transform(X, groups)))
        return [{lab: float(p) for lab, p in zip(self.labels, row)} for row in P]
