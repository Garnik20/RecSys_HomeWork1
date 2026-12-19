"""Автоматическая разметка, фильтр и два уровня градиентного бустинга."""
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

REL = ['title_cos', 'chars', 'common', 'audience', 'min_pop', 'max_pop']
ATTR = REL + ['ppr', 'in_graph', 'in_text', 'src_likes', 'dst_likes', 'dst_views',
              'co_views', 'cond_ctr', 'src_ctr', 'dst_ctr', 'lift', 'length', 'rel']
PERSONAL = ['support', 'sum_rel', 'best_rel', 'sum_attr', 'best_attr', 'mean_attr',
            'ppr_sum', 'title_max', 'dst_likes', 'dst_views', 'dst_ctr', 'like_profile',
            'skip_profile', 'profile_gap', 'user_ctr', 'history_size']


def fit_boost(X, y, cfg, weights=None):
    if len(np.unique(y)) < 2:
        raise ValueError('Нужны оценки обоих классов. Увеличьте выборку или размер списков.')
    model = CatBoostClassifier(loss_function='Logloss', iterations=cfg.trees, depth=6,
                               learning_rate=.09, l2_leaf_reg=4, random_seed=cfg.seed,
                               allow_writing_files=False, verbose=False, thread_count=cfg.threads)
    model.fit(X, y, sample_weight=weights)
    return model


def folds_for_pairs(i, j, n, cfg):
    """Пары (i,j) и (j,i) всегда предсказываются одной моделью."""
    keys = np.minimum(i, j).astype('int64') * n + np.maximum(i, j)
    unique, inv = np.unique(keys, return_inverse=True)
    split = np.random.default_rng(cfg.seed).integers(cfg.folds, size=len(unique))
    return split[inv]


def relevance(pairs, teacher, cat, cfg):
    fold = folds_for_pairs(pairs.src.to_numpy(), pairs.dst.to_numpy(), len(cat.ids), cfg)
    label = np.full(len(pairs), -1, dtype='int8')
    scores = np.zeros(len(pairs), dtype='float32')
    marked = np.isfinite(teacher)
    x = pairs[REL].to_numpy(dtype='float32')
    info = []
    for k in range(cfg.folds):
        train = (fold != k) & marked
        check = fold == k
        if not train.any() or not check.any():
            raise ValueError('Не хватает размеченных пар для разбиения.')
        cut = np.quantile(teacher[train], cfg.label_quantile)
        binary = ((teacher >= cut) & (teacher > 0)).astype('int8')
        model = fit_boost(x[train], binary[train], cfg)
        scores[check] = model.predict_proba(x[check], thread_count=cfg.threads)[:, 1]
        valid = check & marked
        label[valid] = binary[valid]
        info.append({'блок': k + 1, 'обучение': int(train.sum()), 'проверка': int(valid.sum()),
                     'порог разметки': cut, 'доля 1': binary[valid].mean(),
                     'ROC-AUC': roc_auc_score(binary[valid], scores[valid])
                     if np.unique(binary[valid]).size == 2 else np.nan,
                     'AP': average_precision_score(binary[valid], scores[valid])
                     if binary[valid].sum() else np.nan})
    pairs['rel'] = scores
    pairs['proxy'] = label
    cut = float(np.quantile(scores, cfg.drop_fraction))
    pairs['keep'] = scores >= cut
    return pd.DataFrame(info), cut


def list_stats(pairs, cat):
    result = []
    for name, part in [('до', pairs), ('после', pairs.loc[pairs.keep])]:
        lengths = np.bincount(part.src, minlength=len(cat.ids))
        marked = part.proxy[part.proxy >= 0]
        result.append({'фильтр': name, 'пар': len(part), 'размечено': len(marked),
                       'доля связанных': marked.mean(), 'средняя длина': lengths.mean(),
                       'медиана': np.median(lengths), 'пустых': int((lengths == 0).sum())})
    return pd.DataFrame(result).set_index('фильтр')


def training_users(n, cfg):
    """Отдельные пользователи обучают модель пары и модель выдачи."""
    order = np.random.default_rng(cfg.seed + 11).permutation(n)
    return np.split(order, [2 * n // 3])


def fit_attraction(pairs, pool, users, cfg):
    # Сворачиваем повторы (пара, метка) в сумму весов. Это сохраняет вклад
    # каждой строки в логистическую функцию потерь.
    counts = np.zeros((2, len(pairs)), dtype=np.int32)
    weights = np.zeros((2, len(pairs)), dtype=np.float64)
    events = 0
    for u in users:
        p = pool.profile(u, 'train')
        edges, labels = pool.judged(p)
        if not len(edges):
            continue
        _, inv, support = np.unique(pool.dst[edges], return_inverse=True, return_counts=True)
        counts[labels, edges] += 1
        weights[labels, edges] += 1. / support[inv]
        events += len(support)
    y, eid = np.nonzero(counts)
    assert np.all(pool.kept[eid])
    x = pairs[ATTR].to_numpy(dtype='float32')
    model = fit_boost(x[eid], y, cfg, weights[y, eid])
    pairs['attr'] = np.full(len(pairs), np.nan, np.float32)
    pairs.loc[pool.kept, 'attr'] = model.predict_proba(
        x[pool.kept], thread_count=cfg.threads)[:, 1].astype('float32')
    assert np.array_equal(pairs.attr.notna().to_numpy(), pool.kept)
    return model, {'пользователи группы': len(users), 'события в списках': events,
                   'примеров с 0': int(counts[0].sum()), 'примеров с 1': int(counts[1].sum()),
                   'строк с весами': len(eid)}


def fit_personal(pool, users, cfg):
    x, y = [], []
    for u in users:
        p = pool.profile(u, 'train')
        edges, _ = pool.judged(p)
        if len(edges):
            ids, features = pool.features(p, edges)
            x.append(features)
            y.extend(p.labels[int(i)] for i in ids)
    if not x:
        raise ValueError('Нет примеров для пользовательской модели.')
    x = np.concatenate(x)
    y = np.asarray(y, dtype=np.int8)
    model = fit_boost(x, y, cfg)
    stats = {'пользователи группы': len(users), 'события в списках': len(y),
             'примеров с 0': int((y == 0).sum()), 'примеров с 1': int(y.sum()),
             'строк с весами': len(y)}
    return model, stats
