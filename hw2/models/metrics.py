"""Одинаковые множества целей для всех сравниваемых моделей."""
import numpy as np
import pandas as pd
from .pool import order

DISCOUNT = 1.0 / np.log2(np.arange(2, 12))
IDCG = np.r_[0., DISCOUNT.cumsum()]


def score10(top, targets, extra=0):
    """extra — число допустимых целей вне каталога для дополнительной оценки."""
    total = len(targets) + extra
    if not total:
        raise ValueError('У пользователя нет целей для оценки.')
    hits = np.array([i in targets for i in top[:10]], dtype=float)
    return float(hits @ DISCOUNT[:len(hits)] / IDCG[min(10, total)]), hits.sum() / total


def candidate_recall(pool):
    budget = pool.cfg.budget
    sums = np.zeros((2, 3))
    n, all_pos, cold, warm = 0, 0, 0, 0
    for u in range(len(pool.data.uids)):
        p = pool.profile(u, 'val')
        targets = {i for i, y in p.labels.items() if y == 1}
        all_pos += len(targets) + p.other_targets
        cold += p.other_targets
        if not targets:
            continue
        n += 1
        warm += len(targets)
        raw = pool.edges(p, filtered=False)
        for t, edges in enumerate((raw, raw[pool.kept[raw]])):
            ids = pool.aggregate(edges, pool.base, budget)
            sums[t] += (len(ids), len(targets.intersection(ids)) / len(targets), not len(ids))
    if not n:
        raise ValueError('В V нет доступных положительных целей.')
    stats = pd.DataFrame({'средний размер до M': sums[:, 0] / n,
                          f'Recall@{budget}': sums[:, 1] / n,
                          'пустые пулы': sums[:, 2].astype(int)}, index=['до', 'после'])
    return stats, {'пользователи': n, 'без доступных целей': len(pool.data.uids)-n,
                   'положительные V': all_pos, 'вне каталога': cold, 'допустимые': warm}


def grouped_ndcg(pool):
    stats = np.zeros((2, 2))
    total_anchors, observed, positives, mixed = 0, 0, 0, 0
    for u in range(len(pool.data.uids)):
        p = pool.profile(u, 'val')
        total_anchors += len(p.anchors)
        edges, labels = pool.judged(p)
        if not len(edges):
            continue
        # В рамках одного пользователя индексы одной опоры идут подряд.
        cuts = np.r_[0, np.flatnonzero(np.diff(pool.src[edges])) + 1, len(edges)]
        for lo, hi in zip(cuts[:-1], cuts[1:]):
            observed += 1
            g, y = edges[lo:hi], labels[lo:hi]
            targets = set(pool.dst[g[y == 1]])
            if not targets:
                continue
            positives += 1
            informative = len(targets) < len(g)
            mixed += int(informative)
            # У обеих перестановок совпадают все оценённые кандидаты.
            ids = pool.dst[g]
            for t, s in enumerate((pool.rel, pool.attr)):
                ranked = order(ids, s[g], 10)
                ndcg, _ = score10(ranked, targets)
                stats[t, 0] += ndcg
                if informative:
                    stats[t, 1] += ndcg
    report = pd.DataFrame({'NDCG@10 · есть 1': stats[:, 0] / max(1, positives),
                           'NDCG@10 · есть 0 и 1': stats[:, 1] / max(1, mixed)},
                          index=['релевантность', 'аттрактивность'])
    if not mixed:
        report.iloc[:, 1] = np.nan
    if not positives:
        report.iloc[:, 0] = np.nan
    return report, {'всего групп': total_anchors, 'без оценок': total_anchors-observed,
                    'есть оценки, нет 1': observed-positives, 'с единицами': positives,
                    'с обоими классами': mixed}


def evaluate(pool, recs, test):
    """Допустимые цели задаются каталогом H и всей известной историей.
    В знаменатель включены пропуски на этапе генерации и фильтрации.
    """
    assert len(recs) == len(test) == len(pool.data.uids)
    names = list(recs[0][0])
    out = {'в каталоге': [], 'все новые': []}
    audit = {'всего пользователей': len(test), 'без 1 в тесте': 0, 'только повторы': 0,
             'только вне каталога среди новых': 0, 'пользователей в основной оценке': 0,
             'всего оценок 1': 0, 'повторных 1': 0, 'новых 1 вне каталога': 0,
             'допустимых 1': 0, 'пользователей с дополнением по популярности': 0}
    index = pool.cat.index
    for (methods, size), row, (h, a, v) in zip(recs, test, pool.data.parts):
        pos = {i for i, y in row.items() if y == 1}
        new = pos.difference(h, a, v)
        warm = {index[i] for i in new if i in index}
        audit['всего оценок 1'] += len(pos)
        audit['повторных 1'] += len(pos) - len(new)
        audit['новых 1 вне каталога'] += len(new) - len(warm)
        audit['допустимых 1'] += len(warm)
        if not pos:
            audit['без 1 в тесте'] += 1
        elif not new:
            audit['только повторы'] += 1
        elif not warm:
            audit['только вне каталога среди новых'] += 1
        else:
            audit['пользователей в основной оценке'] += 1
            audit['пользователей с дополнением по популярности'] += int(size < 10)
        if new:
            out['все новые'].append([score10(methods[s], warm, len(new)-len(warm)) for s in names])
        if warm:
            out['в каталоге'].append([score10(methods[s], warm) for s in names])
    assert (audit['повторных 1'] + audit['новых 1 вне каталога'] + audit['допустимых 1']
            == audit['всего оценок 1'])
    result = []
    for mode, observations in out.items():
        scores = np.asarray(observations)
        if not len(scores):
            raise ValueError(f'Нет положительных целей для оценки «{mode}». Расширьте каталог.')
        for name, (ndcg, recall) in zip(names, scores.mean(axis=0)):
            result.append({'цели': mode, 'модель': name, 'пользователи': len(scores),
                           'NDCG@10': ndcg, 'Recall@10': recall})
    return pd.DataFrame(result).set_index(['цели', 'модель']), pd.Series(audit, name='количество')


def example_lists(cat, pairs):
    """Первая подходящая опора по ID. Пример не выбирается по результату теста."""
    sizes = pairs.groupby('src').keep.agg(['size', 'sum'])
    ids = sizes.index[(sizes['sum'] >= 5) & (sizes['size'] > sizes['sum'])]
    src = int(ids[0] if len(ids) else sizes['sum'].idxmax())
    group = pairs[pairs.src == src].copy()
    group['кандидат'] = [cat.titles[j][:78] for j in group.dst]
    dropped = group[~group.keep].nsmallest(3, 'rel')
    kept = group[group.keep].copy()
    for col, label in [('rel', 'место R'), ('attr', 'место A')]:
        kept[label] = kept[col].rank(ascending=False, method='first').astype(int)
    cols = ['кандидат', 'title_cos', 'common', 'proxy', 'rel']
    top = kept[(kept['место R'] <= 5) | (kept['место A'] <= 5)].sort_values('место A')
    return (cat.titles[src], dropped[cols].reset_index(drop=True),
            top[cols + ['attr', 'место R', 'место A']].reset_index(drop=True))
