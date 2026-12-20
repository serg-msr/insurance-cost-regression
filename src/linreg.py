"""Linear regression from scratch (NumPy): normal equation and batch gradient descent."""

import numpy as np


class MyLinearRegression:
    """Ordinary least squares linear regression: y_hat = X_b @ w.

    The bias is stored inside the weight vector: a column of ones is prepended
    to X internally, so w[0] is the intercept and w[1:] are the feature weights.
    Do not add a column of ones to X yourself.

    Attributes:
        w (np.ndarray | None): weights of shape (n_features + 1,), None before fitting.
        loss_history (list[tuple[int, float]]): (iteration, train MSE) pairs
            recorded by fit_gd every `log_every` iterations.
    """

    def __init__(self):
        self.w = None
        self.loss_history = []

    # ---------- helpers ----------

    @staticmethod
    def _check_X(X):
        """Convert X to a float array of shape (n_samples, n_features)."""
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError(f"X must be 2D (n_samples, n_features), got shape {X.shape}")
        return X

    @staticmethod
    def _check_y(y, n_samples):
        """Convert y to a float array of shape (n_samples,)."""
        y = np.asarray(y, dtype=float)
        if y.ndim != 1:
            # (n, 1) would silently broadcast X_b @ w - y into an (n, n) matrix
            raise ValueError(f"y must be 1D (n_samples,), got shape {y.shape}")
        if y.shape[0] != n_samples:
            raise ValueError(f"X has {n_samples} rows but y has {y.shape[0]}")
        return y

    def _add_bias(self, X):
        """Prepend a column of ones: (n, k) -> (n, k + 1)."""
        return np.c_[np.ones((X.shape[0], 1)), X]

    # ---------- training ----------

    def fit_normal(self, X, y):
        """Fit with the normal equation: solve (X_bᵀ X_b) w = X_bᵀ y.

        np.linalg.solve is used instead of inverting X_bᵀ X_b: it is faster
        and numerically more stable.

        Args:
            X: features, shape (n_samples, n_features), without a bias column.
            y: target, shape (n_samples,).

        Returns:
            self
        """
        X = self._check_X(X)
        y = self._check_y(y, X.shape[0])
        X_b = self._add_bias(X)

        self.w = np.linalg.solve(X_b.T @ X_b, X_b.T @ y)
        return self

    def fit_gd(self, X, y, lr=0.01, n_iter=10000, log_every=100):
        """Fit with batch gradient descent on MSE.

        Update rule: w <- w - lr * (2/n) * X_bᵀ (X_b w - y), starting from w = 0.
        Features should be standardized, otherwise GD may diverge or crawl.

        Args:
            X: features, shape (n_samples, n_features), without a bias column.
            y: target, shape (n_samples,).
            lr: learning rate (step size).
            n_iter: number of gradient steps.
            log_every: record train MSE into loss_history every this many steps.

        Returns:
            self
        """
        X = self._check_X(X)
        y = self._check_y(y, X.shape[0])
        X_b = self._add_bias(X)
        n = X_b.shape[0]

        self.w = np.zeros(X_b.shape[1])
        self.loss_history = []

        for iteration in range(n_iter):
            errors = X_b @ self.w - y                      # (n,)

            if iteration % log_every == 0:
                self.loss_history.append((iteration, np.mean(errors ** 2)))

            gradient = 2 / n * X_b.T @ errors              # (n_features + 1,)
            self.w -= lr * gradient

        return self

    # ---------- inference ----------

    def predict(self, X):
        """Predict targets.

        Args:
            X: features, shape (n_samples, n_features), without a bias column.

        Returns:
            np.ndarray of shape (n_samples,).
        """
        if self.w is None:
            raise ValueError("Model is not fitted: call fit_normal or fit_gd first")
        X = self._check_X(X)
        return self._add_bias(X) @ self.w

    # ---------- sklearn-style views (handy for comparison) ----------

    @property
    def intercept_(self):
        """Bias term, same meaning as sklearn's LinearRegression.intercept_."""
        return None if self.w is None else self.w[0]

    @property
    def coef_(self):
        """Feature weights, same meaning as sklearn's LinearRegression.coef_."""
        return None if self.w is None else self.w[1:]
