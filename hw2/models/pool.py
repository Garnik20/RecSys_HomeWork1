"""Пользовательские пулы. Индексы каталога отсортированы по исходным ID."""
from dataclasses import dataclass
import numpy as np
from .learning import PERSONAL


@dataclass
class Profile:
    uid: int
    anchors: np.ndarray
    seen: set
    positive: list
    negative: list
    labels: dict
    other_targets: int


def order(items, scores, k):
    return items[np.lexsort((items, -scores))[:k]]


def unit_profile(z, ids):
    if not ids:
        return np.zeros(z.shape[1], dtype='float32')
    vec = z[ids].mean(axis=0)
    return vec / max(1e-8, np.linalg.norm(vec))


class Pool:
    def __init__(self, sample, cat, pairs, z):
        self.data, self.cat, self.cfg = sample, cat, sample.cfg
        self.z = z
        self.src, self.dst = pairs.src.to_numpy(), pairs.dst.to_numpy()
        if np.any(np.diff(self.src) < 0):
            raise ValueError('Ожидается сортировка по src.')
        self.offset = np.searchsorted(self.src, np.arange(len(cat.ids)+1))
        self.kept = pairs.keep.to_numpy()
        self.rel, self.base = pairs.rel.to_numpy(), pairs.retrieval.to_numpy()
        self.ppr, self.lex = pairs.ppr.to_numpy(), pairs.title_cos.to_numpy()
        self.attr = None
        self.ctr = (cat.pop + 20 * cat.pop.sum() / cat.seen.sum()) / (cat.seen + 20)

    def set_attraction(self, pairs):
        assert np.array_equal(pairs.dst, self.dst) and np.array_equal(pairs.src, self.src)
        self.attr = pairs.attr.to_numpy()
        assert np.array_equal(np.isfinite(self.attr), self.kept)

    def profile(self, u, phase):
        h, a, v = self.data.parts[u]
        if phase == 'train':
            known, next_events = h, a
        elif phase == 'val':
            known, next_events = h | a, v
        elif phase == 'final':
            known, next_events = h | a | v, {}
        else:
            raise ValueError(phase)
        idx = self.cat.index
        local = {idx[i]: y for i, y in known.items() if i in idx}
        pos = sorted(i for i, y in local.items() if y == 1)
        neg = sorted(i for i, y in local.items() if y == 0)
        uid = self.data.uids[u]
        rng = np.random.default_rng([self.cfg.seed, uid % (2**64), 7])
        anchors = np.asarray(pos, dtype='int32')
        if len(anchors) > self.cfg.anchors:
            anchors = np.sort(rng.choice(anchors, size=self.cfg.anchors, replace=False))
        labels = {idx[i]: int(y) for i, y in next_events.items()
                  if i in idx and y in (0, 1) and i not in known}
        cold = sum(y == 1 and i not in idx for i, y in next_events.items())
        return Profile(uid, anchors, set(local), pos, neg, labels, cold)

    def edges(self, p, filtered=True):
        if not len(p.anchors):
            return np.empty(0, dtype='int32')
        edges = np.concatenate([np.arange(self.offset[i], self.offset[i+1], dtype='int32')
                                for i in p.anchors])
        if filtered:
            edges = edges[self.kept[edges]]
        return edges[~np.isin(self.dst[edges], list(p.seen))]

    def judged(self, p):
        e = self.edges(p)
        e = e[np.isin(self.dst[e], list(p.labels))]
        return e, np.array([p.labels[i] for i in self.dst[e]], dtype='int8')

    def baseline(self, p, k=10):
        top = []
        for j in self.cat.popular:
            if j not in p.seen:
                top.append(int(j))
                if len(top) == k:
                    break
        return top

    def aggregate(self, edges, score, k):
        ids, inv = np.unique(self.dst[edges], return_inverse=True)
        return order(ids, np.bincount(inv, weights=score[edges]), k)

    def features(self, p, edges):
        ids, inv, cnt = np.unique(self.dst[edges], return_inverse=True, return_counts=True)

        def total(scores):
            return np.bincount(inv, weights=scores[edges], minlength=len(ids))

        def maximum(scores):
            out = np.zeros(len(ids), dtype='float32')
            np.maximum.at(out, inv, scores[edges])
            return out

        likes = self.z[ids] @ unit_profile(self.z, p.positive)
        skips = self.z[ids] @ unit_profile(self.z, p.negative)
        n_history = len(p.positive) + len(p.negative)
        x = np.column_stack([
            cnt, total(self.rel), maximum(self.rel), total(self.attr), maximum(self.attr),
            total(self.attr) / cnt, total(self.ppr), maximum(self.lex), self.cat.pop[ids],
            self.cat.seen[ids], self.ctr[ids], likes, skips, likes-skips,
            np.full(len(ids), len(p.positive) / max(n_history, 1)),
            np.full(len(ids), n_history)]).astype('float32')
        assert x.shape == (len(ids), len(PERSONAL))
        return ids, x


def fill(top, popular):
    top = list(map(int, top))
    if len(top) < 10:
        top.extend(i for i in popular if i not in top)
    return top[:10]


def recommend(pool, model, phase='final'):
    """Тестовых оценок в аргументах нет. Предсказания CatBoost считаем пакетами."""
    result = []
    cfg = pool.cfg
    for start in range(0, len(pool.data.uids), 96):
        batch, matrices = [], []
        for u in range(start, min(start + 96, len(pool.data.uids))):
            p = pool.profile(u, phase)
            raw = pool.edges(p, filtered=False)
            kept = raw[pool.kept[raw]]
            ids, features = pool.features(p, kept)
            popular = pool.baseline(p)
            methods = {'Популярность': popular,
                       'i2i · до фильтра': fill(pool.aggregate(raw, pool.base, 10), popular),
                       'i2i · после фильтра': fill(pool.aggregate(kept, pool.base, 10), popular),
                       'i2i · релевантность': fill(pool.aggregate(kept, pool.rel, 10), popular),
                       'i2i · аттрактивность': fill(pool.aggregate(kept, pool.attr, 10), popular)}
            matrices.append(features)
            batch.append((p, ids, methods))
        x = np.concatenate(matrices)
        probs = (model.predict_proba(x, thread_count=cfg.threads)[:, 1]
                 if len(x) else np.array([]))
        offset = 0
        for p, ids, methods in batch:
            score = probs[offset:offset+len(ids)]
            offset += len(ids)
            methods['CatBoost · персонально'] = fill(order(ids, score, 10), methods['Популярность'])
            for top in methods.values():
                assert len(top) == len(set(top)) == min(10, len(pool.cat.ids) - len(p.seen))
                assert not p.seen.intersection(top)
            result.append((methods, len(ids)))
        assert offset == len(probs)
    return result
