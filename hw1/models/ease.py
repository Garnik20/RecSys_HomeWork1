import numpy as np
from scipy.linalg import cho_factor, cho_solve


class EASE:
    def __init__(self, regularization=300.0):
        self.regularization = regularization

    def fit(self, data):
        self.history = data.positive.tocsr().astype(np.float64)
        gram = (self.history.T @ self.history).toarray()
        gram.flat[::gram.shape[0] + 1] += self.regularization
        inverse = cho_solve(cho_factor(gram, overwrite_a=True, check_finite=False),
                            np.eye(gram.shape[0]), check_finite=False)
        self.weights = inverse / (-np.diag(inverse)[None, :])
        np.fill_diagonal(self.weights, 0.)
        return self

    def score(self, users):
        return self.history[users] @ self.weights
