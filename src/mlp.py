"""A multilayer perceptron for binary classification, written from scratch in NumPy.

Forward pass, backpropagation and mini-batch gradient descent are all implemented
by hand. The class follows the scikit-learn estimator interface (fit / predict /
predict_proba) only so it can be dropped into the same Pipeline and
cross-validation code as the other models. No sklearn code is used for learning.

Architecture:  input -> [Linear -> ReLU] x L -> Linear -> sigmoid
Loss:          binary cross-entropy + (l2 / 2n) * sum of squared weights
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


def relu(z):
    return np.maximum(0.0, z)


def relu_grad(z):
    return (z > 0).astype(z.dtype)


def sigmoid(z):
    # numerically stable: never exponentiates a large positive number
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


class MLPFromScratch(ClassifierMixin, BaseEstimator):
    def __init__(self, hidden_sizes=(16,), learning_rate=0.05, l2=0.01,
                 epochs=200, batch_size=32, random_state=0):
        self.hidden_sizes = hidden_sizes
        self.learning_rate = learning_rate
        self.l2 = l2
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state

    # ---------- parameters ----------
    def _init_params(self, n_in):
        rng = np.random.default_rng(self.random_state)
        sizes = [n_in, *self.hidden_sizes, 1]
        self.W_, self.b_ = [], []
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
            # He initialisation suits ReLU layers
            self.W_.append(rng.normal(0.0, np.sqrt(2.0 / fan_in), size=(fan_in, fan_out)))
            self.b_.append(np.zeros(fan_out))

    # ---------- forward ----------
    def _forward(self, X):
        """Returns the output probabilities and the cache needed for backprop."""
        a = X
        cache = [(None, a)]  # (pre-activation z, activation a) per layer
        n_layers = len(self.W_)
        for i, (W, b) in enumerate(zip(self.W_, self.b_)):
            z = a @ W + b
            a = sigmoid(z) if i == n_layers - 1 else relu(z)
            cache.append((z, a))
        return a.ravel(), cache

    def _loss(self, p, y, n_total):
        eps = 1e-12
        p = np.clip(p, eps, 1 - eps)
        bce = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        reg = (self.l2 / (2 * n_total)) * sum(np.sum(W ** 2) for W in self.W_)
        return bce + reg

    # ---------- backward ----------
    def _backward(self, y, cache, n_total):
        """Gradients of the loss with respect to every W and b."""
        m = y.shape[0]
        p = cache[-1][1]                    # (m, 1)
        # sigmoid + BCE: dL/dz_out simplifies to (p - y) / m
        delta = (p - y.reshape(-1, 1)) / m
        gW, gb = [None] * len(self.W_), [None] * len(self.b_)
        for i in reversed(range(len(self.W_))):
            a_prev = cache[i][1]
            gW[i] = a_prev.T @ delta + (self.l2 / n_total) * self.W_[i]
            gb[i] = delta.sum(axis=0)
            if i > 0:
                z_prev = cache[i][0]
                delta = (delta @ self.W_[i].T) * relu_grad(z_prev)
        return gW, gb

    # ---------- training ----------
    def fit(self, X, y, X_val=None, y_val=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.classes_ = np.array([0, 1])
        n = X.shape[0]
        self._init_params(X.shape[1])
        rng = np.random.default_rng(self.random_state + 1)
        self.history_ = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

        for _ in range(self.epochs):
            order = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                idx = order[start:start + self.batch_size]
                _, cache = self._forward(X[idx])
                gW, gb = self._backward(y[idx], cache, n)
                for i in range(len(self.W_)):
                    self.W_[i] -= self.learning_rate * gW[i]
                    self.b_[i] -= self.learning_rate * gb[i]

            p_tr, _ = self._forward(X)
            self.history_["train_loss"].append(self._loss(p_tr, y, n))
            self.history_["train_acc"].append(np.mean((p_tr >= 0.5) == y))
            if X_val is not None:
                Xv = np.asarray(X_val, dtype=float)
                yv = np.asarray(y_val, dtype=float)
                p_v, _ = self._forward(Xv)
                self.history_["val_loss"].append(self._loss(p_v, yv, n))
                self.history_["val_acc"].append(np.mean((p_v >= 0.5) == yv))
        return self

    def predict_proba(self, X):
        p, _ = self._forward(np.asarray(X, dtype=float))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def gradient_check(n_samples=20, n_features=6, hidden_sizes=(5, 4), l2=0.1, seed=0):
    """Compares backprop gradients with finite differences. Returns the max relative error."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_samples, n_features))
    y = rng.integers(0, 2, size=n_samples).astype(float)
    net = MLPFromScratch(hidden_sizes=hidden_sizes, l2=l2, random_state=seed)
    net._init_params(n_features)
    # Non-zero biases keep pre-activations away from ReLU's kink at exactly 0, where the
    # function has no derivative and finite differences would disagree with any backprop.
    net.b_ = [rng.normal(0.0, 0.1, size=b.shape) for b in net.b_]

    _, cache = net._forward(X)
    gW, gb = net._backward(y, cache, n_samples)

    eps, worst = 1e-5, 0.0
    for params, grads in ((net.W_, gW), (net.b_, gb)):
        for P, G in zip(params, grads):
            it = np.nditer(P, flags=["multi_index"])
            for _ in it:
                ix = it.multi_index
                old = P[ix]
                P[ix] = old + eps
                lp = net._loss(net._forward(X)[0], y, n_samples)
                P[ix] = old - eps
                lm = net._loss(net._forward(X)[0], y, n_samples)
                P[ix] = old
                num = (lp - lm) / (2 * eps)
                rel = abs(num - G[ix]) / max(1e-8, abs(num) + abs(G[ix]))
                worst = max(worst, rel)
    return worst
