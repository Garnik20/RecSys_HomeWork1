import numpy as np
from scipy.special import expit


class FactorizationMachine:
    def __init__(self, factors=16, learning_rate=.01, regularization=1e-5,
                 epochs=8, batch_size=1024, metadata=True, seed=42):
        self.factors, self.learning_rate = factors, learning_rate
        self.regularization, self.epochs = regularization, epochs
        self.batch_size, self.metadata, self.seed = batch_size, metadata, seed

    def fit(self, data):
        self.data = data
        rng = np.random.default_rng(self.seed)
        f = data.frame
        users = f.user_idx.to_numpy()
        items = f.item_idx.to_numpy()
        times = f.timestamp.to_numpy()
        labels = (f.rating.to_numpy() >= 4).astype(float)
        positive_rows = np.flatnonzero(labels)
        negative_users = users[positive_rows]
        negative_items = rng.integers(data.n_items, size=len(positive_rows))
        known = users.astype(np.int64) * data.n_items + items
        invalid = np.isin(negative_users.astype(np.int64) * data.n_items + negative_items, known)
        while invalid.any():
            negative_items[invalid] = rng.integers(data.n_items, size=invalid.sum())
            invalid = np.isin(negative_users.astype(np.int64) * data.n_items + negative_items, known)
        features = data.features.encode(
            np.r_[users, negative_users], np.r_[items, negative_items],
            np.r_[times, times[positive_rows]], metadata=self.metadata)
        labels = np.r_[labels, np.zeros(len(positive_rows))]
        n = data.features.n_features if self.metadata else data.n_users + data.n_items
        self.linear = np.zeros(n)
        self.factors_ = rng.normal(0, .03, (n, self.factors))
        self.bias = 0.
        ml, vl = np.zeros(n), np.zeros(n)
        mv, vv = np.zeros_like(self.factors_), np.zeros_like(self.factors_)
        clocks = np.zeros(n, dtype=np.int64)
        mb = vb = 0.
        step = 0
        self.loss_history = []
        for _ in range(self.epochs):
            order = rng.permutation(len(labels))
            loss = 0.
            for start in range(0, len(order), self.batch_size):
                rows = order[start:start + self.batch_size]
                x, y = features[rows], labels[rows]
                v = self.factors_[x]
                sums = v.sum(axis=1)
                logits = self.bias + self.linear[x].sum(axis=1)
                logits += .5 * (sums ** 2 - (v * v).sum(axis=1)).sum(axis=1)
                loss += np.logaddexp(0, logits).sum() - y @ logits
                error = (expit(logits) - y) / len(rows)
                ids, inverse = np.unique(x.ravel(), return_inverse=True)
                gl = np.zeros(len(ids)); gv = np.zeros((len(ids), self.factors))
                np.add.at(gl, inverse, np.repeat(error, x.shape[1]))
                raw_grad = error[:, None, None] * (sums[:, None, :] - v)
                np.add.at(gv, inverse, raw_grad.reshape(-1, self.factors))
                gl += self.regularization * self.linear[ids]
                gv += self.regularization * self.factors_[ids]
                clocks[ids] += 1
                ml[ids] = .9 * ml[ids] + .1 * gl
                vl[ids] = .999 * vl[ids] + .001 * gl ** 2
                mv[ids] = .9 * mv[ids] + .1 * gv
                vv[ids] = .999 * vv[ids] + .001 * gv ** 2
                correction1 = 1 - .9 ** clocks[ids]
                correction2 = 1 - .999 ** clocks[ids]
                self.linear[ids] -= self.learning_rate * (ml[ids] / correction1) / (
                    np.sqrt(vl[ids] / correction2) + 1e-8)
                self.factors_[ids] -= self.learning_rate * (mv[ids] / correction1[:, None]) / (
                    np.sqrt(vv[ids] / correction2[:, None]) + 1e-8)
                step += 1
                gb = error.sum(); mb = .9 * mb + .1 * gb; vb = .999 * vb + .001 * gb ** 2
                self.bias -= self.learning_rate * (mb / (1 - .9 ** step)) / (
                    np.sqrt(vb / (1 - .999 ** step)) + 1e-8)
            self.loss_history.append(float(loss / len(labels)))
        return self

    def _summaries(self, x):
        v = self.factors_[x]
        sums = v.sum(axis=1)
        own = self.linear[x].sum(axis=1) + .5 * (
            sums ** 2 - (v * v).sum(axis=1)).sum(axis=1)
        return sums, own

    def score(self, users):
        u, i = self.data.features.at_cutoff(users, self.metadata)
        us, ub = self._summaries(u)
        its, ib = self._summaries(i)
        return self.bias + ub[:, None] + ib[None, :] + us @ its.T
