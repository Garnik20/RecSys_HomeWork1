import numpy as np


class ImplicitALS:
    def __init__(self, factors=24, regularization=1.0, alpha=10.0, epochs=8, seed=42):
        self.factors, self.regularization = factors, regularization
        self.alpha, self.epochs, self.seed = alpha, epochs, seed

    def make_targets(self, data):
        return (data.frame.rating.to_numpy() >= 4).astype(np.float64)

    def fit(self, data):
        self.observed = data.observed.tocsr().astype(np.float64)
        self.targets = data.matrix(self.make_targets(data)).tocsr()
        rng = np.random.default_rng(self.seed)
        self.users = rng.normal(0, .05, (self.observed.shape[0], self.factors))
        self.items = rng.normal(0, .05, (self.observed.shape[1], self.factors))
        for _ in range(self.epochs):
            self.users = self._update(self.observed, self.targets, self.items)
            self.items = self._update(self.observed.T.tocsr(), self.targets.T.tocsr(), self.users)
        return self

    def _update(self, observed, targets, fixed):
        base = fixed.T @ fixed + self.regularization * np.eye(self.factors)
        out = np.zeros((observed.shape[0], self.factors))
        assert np.array_equal(observed.indptr, targets.indptr)
        assert np.array_equal(observed.indices, targets.indices)
        for row in range(observed.shape[0]):
            a, b = observed.indptr[row:row + 2]
            if a == b:
                continue
            y = fixed[observed.indices[a:b]]
            p = targets.data[a:b]
            lhs = base + self.alpha * (y.T @ y)
            rhs = y.T @ ((1 + self.alpha) * p)
            out[row] = np.linalg.solve(lhs, rhs)
        return out

    def score(self, users):
        return self.users[users] @ self.items.T
