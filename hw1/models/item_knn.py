import numpy as np
from scipy import sparse


class ItemKNN:
    def __init__(self, k=100, shrinkage=10.0):
        self.k, self.shrinkage = k, shrinkage

    def fit(self, data):
        self.history = data.positive.tocsr().astype(np.float64)
        gram = (self.history.T @ self.history).tocoo()
        norms = np.sqrt(np.asarray(self.history.power(2).sum(axis=0)).ravel())
        similarity = gram.data / np.maximum(norms[gram.row] * norms[gram.col], 1e-12)
        similarity *= gram.data / (gram.data + self.shrinkage)
        matrix = sparse.csr_matrix((similarity, (gram.row, gram.col)), shape=gram.shape)
        matrix.setdiag(0)
        matrix.eliminate_zeros()
        rows, cols, values = [], [], []
        matrix = matrix.tocsc()
        for j in range(matrix.shape[1]):
            start, end = matrix.indptr[j:j + 2]
            idx, val = matrix.indices[start:end], matrix.data[start:end]
            order = np.lexsort((idx, -val))[:self.k]
            rows.extend(idx[order]); cols.extend([j] * len(order)); values.extend(val[order])
        self.weights = sparse.csr_matrix((values, (rows, cols)), shape=matrix.shape)
        return self

    def score(self, users):
        return (self.history[users] @ self.weights).toarray()
