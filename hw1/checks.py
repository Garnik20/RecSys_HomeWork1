import numpy as np
import pandas as pd
from scipy import sparse
from data_utils import TrainingData, PrefixLookup
from models import ItemKNN, ImplicitALS, EASE, FactorizationMachine, CustomImplicitALS
from evaluation import evaluate, recommend


def run_checks():
    frame = pd.DataFrame({'user_idx': [0, 0, 0, 1, 1, 2, 2],
                          'item_idx': [0, 1, 2, 0, 3, 1, 4],
                          'rating': [5., 2., 4., 4., 5., 5., 1.],
                          'timestamp': [10, 10, 20, 10, 30, 20, 30]})
    history = PrefixLookup(frame, 'user_idx')
    counts, totals = history.query(np.array([0, 0, 0, 2]), np.array([10, 20, 21, 20]))
    np.testing.assert_equal(counts, [0, 2, 3, 0])
    np.testing.assert_allclose(totals, [0, 7, 11, 0])
    data = TrainingData(frame, 3, 15, 40)
    model = ImplicitALS(factors=3, epochs=1, alpha=4, regularization=.7)
    fixed = np.random.default_rng(2).normal(size=(15, 3))
    target = data.matrix((frame.rating.to_numpy() >= 4).astype(float))
    result = model._update(data.observed, target, fixed)
    c = 1 + 4 * data.observed.toarray()[0]
    p = target.toarray()[0]
    expected = np.linalg.solve(fixed.T @ (c[:, None] * fixed) + .7 * np.eye(3), fixed.T @ (c * p))
    np.testing.assert_allclose(result[0], expected, atol=1e-10)
    baseline = ImplicitALS().make_targets(data)
    custom = CustomImplicitALS().make_targets(data)
    assert np.any(np.abs(baseline - custom) > 1e-6)
    assert np.all(custom[baseline == 0] == 0) and np.all((custom >= 0) & (custom <= 1))
    for estimator in [ItemKNN(k=2), ImplicitALS(factors=3, epochs=2),
                      EASE(regularization=2), CustomImplicitALS(factors=3, epochs=2),
                      FactorizationMachine(factors=3, epochs=2, batch_size=8)]:
        estimator.fit(data)
        scores = estimator.score([0, 1])
        assert scores.shape == (2, 15) and np.isfinite(scores).all()
        recs = recommend(estimator, data, [0, 1], k=10)
        for user, items in enumerate(recs):
            assert len(set(items)) == 10
            assert not set(items) & set(frame[frame.user_idx == user].item_idx)
        if isinstance(estimator, FactorizationMachine):
            ids = data.features.encode(np.array([0]), np.array([5]), np.array([40]))
            v = estimator.factors_[ids]
            exact = estimator.bias + estimator.linear[ids].sum() + .5 * (
                v.sum(axis=1) ** 2 - (v * v).sum(axis=1)).sum()
            np.testing.assert_allclose(scores[0, 5], exact, atol=1e-10)
        if isinstance(estimator, EASE):
            np.testing.assert_equal(np.diag(estimator.weights), 0.)
            x = data.positive.toarray()
            grad = (x.T @ x + 2 * np.eye(15)) @ estimator.weights - x.T @ x
            np.fill_diagonal(grad, 0.)
            np.testing.assert_allclose(grad, 0., atol=1e-10)
    class Fixed:
        def score(self, users):
            return np.tile(np.arange(15)[::-1], (len(users), 1))
    empty = type('Empty', (), {'n_items': 15, 'observed': sparse.csr_matrix((1, 15))})()
    metrics = evaluate(Fixed(), empty, {0: np.array([0, 2, 14])})
    np.testing.assert_allclose(metrics['Recall@10'], 2 / 3)
    np.testing.assert_allclose(metrics['NDCG@10'], (1 + 1 / np.log2(4)) /
                               (1 + 1 / np.log2(3) + 1 / np.log2(4)))
    print('Checks passed: causal history, dense ALS equation, EASE optimum, FM formula, masking, metrics.')


if __name__ == '__main__':
    run_checks()
