"""Граф Personalized PageRank, текстовые соседи и признаки направленных пар."""
import numpy as np
import pandas as pd
from scipy import sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

BLOCK = 128
STOP = ['для', 'как', 'так', 'или', 'все', 'при', 'его', 'это', 'что', 'она', 'был',
        'они', 'уже', 'только', 'можно', 'даже', 'если', 'будет', 'вот', 'также',
        'когда', 'который', 'было', 'свои', 'чтобы', 'кто', 'после', 'этот', 'очень']


def blocks(n, size=BLOCK):
    for start in range(0, n, size):
        yield start, min(n, start + size)


def best(matrix, start, k):
    """Исключить самопары и нулевые веса. В столбцах ID упорядочены."""
    r = np.arange(len(matrix))
    matrix[r, start + r] = 0
    idx = np.argsort(-matrix, axis=1, kind='stable')[:, :k]
    vals = np.take_along_axis(matrix, idx, axis=1)
    i, j = np.nonzero(vals > 0)
    return start + i, idx[i, j], vals[i, j]


def transition(cat, degree):
    # Вес = cosine по совместным лайкам с поправкой на редкие совпадения.
    x = cat.likes
    n = len(cat.ids)
    a, b, w = [], [], []
    for lo, hi in blocks(n):
        co = (x[:, lo:hi].T @ x).toarray()
        sim = co * (co / (co + 3)) / np.sqrt(cat.pop[lo:hi, None] * cat.pop[None, :])
        i, j, s = best(sim, lo, degree)
        a.append(i)
        b.append(j)
        w.append(s)
    t = sp.csr_matrix((np.concatenate(w), (np.concatenate(a), np.concatenate(b))),
                      shape=(n, n), dtype=np.float32)
    # Изолированные вершины остаются на месте.
    t = t + sp.diags((t.sum(axis=1).A1 == 0).astype(np.float32), format='csr')
    return normalize(t, norm='l1', axis=1, copy=False)


def personalized_pagerank(t, src, cfg):
    """Несколько одновременных запросов. Столбец Q соответствует одной опоре."""
    q = np.zeros((t.shape[0], len(src)), dtype=np.float32)
    col = np.arange(len(src))
    q[src, col] = 1
    transposed = t.T.tocsr()
    for _ in range(cfg.ppr_steps):
        q = transposed @ q
        q *= cfg.damping
        q[src, col] += 1 - cfg.damping
    return q.T.copy()


def text_matrix(texts, max_features, **kwargs):
    return TfidfVectorizer(sublinear_tf=True, min_df=1, max_df=.85, dtype=np.float32,
                           max_features=max_features, **kwargs).fit_transform(texts).tocsr()


def pairwise_cos(x, i, j):
    out = np.empty(len(i), dtype='float32')
    for lo, hi in blocks(len(i), 4096):
        out[lo:hi] = x[i[lo:hi]].multiply(x[j[lo:hi]]).sum(axis=1).A1
    return out


def embedding_cos(z, i, j):
    out = np.empty(len(i), dtype='float32')
    for lo, hi in blocks(len(i), 8192):
        out[lo:hi] = np.einsum('ij,ij->i', z[i[lo:hi]], z[j[lo:hi]])
    return out


def generate(cat, cfg):
    """Один отсортированный по (src, dst) DataFrame, без дублей и самопар."""
    n = len(cat.ids)
    title = text_matrix(cat.titles, 40000, ngram_range=(1, 2), stop_words=STOP)
    chars = text_matrix(cat.titles, 50000, analyzer='char_wb', ngram_range=(3, 4))
    graph = transition(cat, cfg.graph_degree)
    pos, obs = cat.likes, cat.views
    pieces = []
    for lo, hi in blocks(n):
        ppr = personalized_pagerank(graph, np.arange(lo, hi), cfg)
        lex = (title[lo:hi] @ title.T).toarray()
        gi, gj, _ = best(ppr, lo, cfg.graph_k)
        ti, tj, _ = best(lex, lo, cfg.text_k)
        a, b = np.divmod(np.union1d(gi * n + gj, ti * n + tj), n)
        local = a - lo
        # Нужны только выбранные пары, полные матрицы между блоками не сохраняются.
        n11 = (pos[:, lo:hi].T @ pos).toarray()[local, b]
        n1x = (pos[:, lo:hi].T @ obs).toarray()[local, b]
        pieces.append(pd.DataFrame(dict(
            src=a.astype('int32'), dst=b.astype('int32'), ppr=ppr[local, b],
            title_cos=lex[local, b], common=n11, audience=n11 / np.sqrt(cat.pop[a] * cat.pop[b]),
            co_views=n1x, in_graph=np.isin(a*n+b, gi*n+gj).astype('int8'),
            in_text=np.isin(a*n+b, ti*n+tj).astype('int8'))))
    pairs = pd.concat(pieces, ignore_index=True)
    i, j = pairs.src.to_numpy(), pairs.dst.to_numpy()
    pairs['chars'] = pairwise_cos(chars, i, j)
    pairs['src_likes'], pairs['dst_likes'] = cat.pop[i], cat.pop[j]
    pairs['dst_views'] = cat.seen[j]
    prior = cat.pop.sum() / cat.seen.sum()
    ctr = (cat.pop + 20 * prior) / (cat.seen + 20)
    pairs['src_ctr'], pairs['dst_ctr'] = ctr[i], ctr[j]
    pairs['cond_ctr'] = (pairs.common + 8 * ctr[j]) / (pairs.co_views + 8)
    pairs['lift'] = pairs.cond_ctr / ctr[j]
    pairs['length'] = np.array([len(s) for s in cat.titles], dtype='float32')[j]
    pairs['min_pop'] = np.minimum(cat.pop[i], cat.pop[j])
    pairs['max_pop'] = np.maximum(cat.pop[i], cat.pop[j])
    # Для сравнения фильтра нужен единый порядок, не зависящий от его порога.
    for feature in ('ppr', 'title_cos'):
        rank = pairs.groupby('src', sort=False)[feature].rank(method='first', ascending=False)
        pairs['rr_' + feature] = np.where(pairs[feature] > 0, 1 / (20 + rank), 0).astype('float32')
    pairs['retrieval'] = pairs.rr_ppr + pairs.rr_title_cos
    assert len(pairs) and not (i == j).any() and not pairs.duplicated(['src', 'dst']).any()
    return pairs


def teach(pairs, cat, cfg):
    """Разметка только по телу публикаций. Входы учителя не передаются классификатору."""
    body = text_matrix(cat.bodies, 35000, stop_words=STOP, token_pattern=r'(?u)\b\w\w\w+\b')
    dim = min(cfg.dim, min(body.shape) - 1)
    if dim < 2:
        raise ValueError('Недостаточно слов для LSA. Проверьте content.')
    svd = TruncatedSVD(n_components=dim, n_iter=5, random_state=cfg.seed)
    z = normalize(svd.fit_transform(body))
    i, j = pairs.src.to_numpy(), pairs.dst.to_numpy()
    good = (body.getnnz(axis=1) > 0) & (np.linalg.norm(z, axis=1) > 0)
    valid = good[i] & good[j]
    lex = pairwise_cos(body, i, j)
    sem = np.clip(embedding_cos(z, i, j), 0, 1)
    teacher = (np.sqrt(np.clip(lex, 0, 1)) + sem) / 2
    teacher[~valid] = np.nan
    return teacher, z
