import numpy as np


def ground_truth(frame):
    relevant = frame[(frame.user_idx >= 0) & (frame.item_idx >= 0) & (frame.rating >= 4)]
    return {int(u): np.sort(g.item_idx.unique()) for u, g in relevant.groupby('user_idx', sort=True)}


def recommend(model, training, users, k=10):
    users = np.asarray(users, dtype=int)
    scores = np.asarray(model.score(users), dtype=float).copy()
    if scores.shape != (len(users), training.n_items) or not np.isfinite(scores).all():
        raise ValueError('Invalid model score matrix')
    for row, user in enumerate(users):
        start, end = training.observed.indptr[user:user + 2]
        scores[row, training.observed.indices[start:end]] = -np.inf
    # Stable ties follow the same lexical-ASIN order for every method.
    result = np.argsort(-scores, axis=1, kind='stable')[:, :k]
    if not np.isfinite(np.take_along_axis(scores, result, axis=1)).all():
        raise ValueError('Fewer than K eligible candidates')
    return result


def evaluate(model, training, truth, k=10, batch_size=128):
    users = np.array(sorted(truth), dtype=int)
    if not len(users):
        raise ValueError('No eligible users')
    recall, ndcg, precision, catalogue = [], [], [], set()
    discounts = 1 / np.log2(np.arange(2, k + 2))
    for start in range(0, len(users), batch_size):
        batch = users[start:start + batch_size]
        recommendations = recommend(model, training, batch, k)
        for user, items in zip(batch, recommendations):
            hits = np.isin(items, truth[user]).astype(float)
            recall.append(hits.sum() / len(truth[user]))
            precision.append(hits.sum() / k)
            ndcg.append(hits @ discounts / discounts[:min(k, len(truth[user]))].sum())
            catalogue.update(items.tolist())
    return {'NDCG@10': float(np.mean(ndcg)), 'Recall@10': float(np.mean(recall)),
            'Precision@10': float(np.mean(precision)),
            'Coverage@10': len(catalogue) / training.n_items,
            'evaluated_users': len(users)}
