"""Чтение CSV по строкам. Строим историю, не обращаясь к меткам теста."""
import ast
import csv
from collections import Counter
from dataclasses import dataclass
import gzip
import heapq
import html
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy import sparse as sp

from .config import Config

csv.field_size_limit(128 * 2**20)
EVENT_KEYS = ('trainTimestamps', 'trainTimeStamps', 'trainTimes', 'trainDates')


def rows(path):
    with gzip.open(path, 'rt', encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def mapping(raw):
    if not raw or raw.strip().lower() in ('nan', 'none', 'null', '{}'):
        return {}
    try:
        # В оригинале ключи могут иметь одинарные кавычки.
        d = json.loads(raw.replace("'", '"'))
    except json.JSONDecodeError:
        d = ast.literal_eval(raw)
    if not isinstance(d, dict):
        raise ValueError('Ожидался словарь оценок.')
    return d


def ratings(raw):
    out, dates = {}, {}
    for key, value in mapping(raw).items():
        item = int(key)  # без преобразования длинных идентификаторов во float
        if isinstance(value, dict):
            if 'timestamp' in value:
                dates[item] = value['timestamp']
            value = value['rating']
        value = float(value)
        if not np.isfinite(value):
            raise ValueError('В словаре есть нечисловая оценка.')
        out[item] = int(value) if value.is_integer() else value
    return out, dates


def split(uid, events, cfg, dates=None):
    """60/20/20. Для дат при совпадении времени порядок задаёт ID."""
    ids = sorted(events)
    if dates:
        if set(ids) != set(dates) or any(t is None for t in dates.values()):
            raise ValueError('Временные метки заданы только для части событий.')
        try:
            t = {i: float(dates[i]) for i in ids}
        except (ValueError, TypeError):
            ts = pd.to_datetime([dates[i] for i in ids], utc=True, errors='raise')
            t = dict(zip(ids, ts))
        ids.sort(key=lambda i: (t[i], i))
    else:
        rng = np.random.default_rng([cfg.seed, uid % (2**64)])
        rng.shuffle(ids)
    n = len(ids) // 5
    return tuple({i: events[i] for i in group}
                 for group in (ids[:-2*n], ids[-2*n:-n], ids[-n:]))


@dataclass
class Sample:
    path: Path
    cfg: Config
    uids: list
    parts: list
    all_train_items: set
    counts: pd.DataFrame
    lengths: np.ndarray
    popularity: Counter
    eligible: int
    dated_users: int


def counts(n, items, y):
    return {'пользователи': n, 'статьи': len(items), 'события': sum(y.values()),
            'оценка 0': y[0], 'оценка 1': y[1],
            'прочие': sum(y.values()) - y[0] - y[1]}


def sample_train(path, cfg):
    """Равномерная подвыборка по случайному приоритету. Порядок CSV фиксирован."""
    rng = np.random.default_rng(cfg.seed)
    heap, uids, eligible = [], set(), 0
    all_y, all_items, pop = Counter(), set(), Counter()
    lengths = []
    for row in rows(path / 'user_ratings.gz'):
        u = int(row['userId'])
        if u in uids:
            raise ValueError('Ожидается одна строка на пользователя.')
        uids.add(u)
        train, times = ratings(row['trainRatings'])
        all_y.update(train.values())
        all_items.update(train)
        pop.update(i for i, y in train.items() if y == 1)
        lengths.append(len(train))
        if len(train) < cfg.min_events or sum(y == 1 for y in train.values()) < cfg.min_likes:
            continue
        eligible += 1
        priority = float(rng.random())
        if len(heap) == cfg.users and priority <= heap[0][0]:
            continue
        for key in EVENT_KEYS:
            if row.get(key):
                times = {int(i): t for i, t in mapping(row[key]).items()}
                break
        # Храним только train выбранных пользователей. testRatings не разбираем.
        heapq.heappush(heap, (priority, u, train, times))
        if len(heap) > cfg.users:
            heapq.heappop(heap)
    if not heap:
        raise ValueError('После отбора не осталось пользователей. Проверьте конфигурацию.')
    n = len(heap)
    summary = {'исходный train': counts(len(uids), all_items, all_y)}
    users, parts = [], []
    dated = sum(bool(t) for _, _, _, t in heap)
    if dated not in (0, n):
        raise ValueError('Часть пользователей не имеет временных меток.')
    for _, u, events, ts in sorted(heap, key=lambda x: x[1]):
        h, a, v = split(u, events, cfg, ts)
        assert not (h.keys() & a.keys() or h.keys() & v.keys() or a.keys() & v.keys())
        assert len(h) + len(a) + len(v) == len(events)
        users.append(u)
        parts.append((h, a, v))
    for label, idx in [('выбранный train', (0, 1, 2)), ('H · история', (0,)),
                       ('A · обучение', (1,)), ('V · валидация', (2,))]:
        votes, items = Counter(), set()
        for row in parts:
            for j in idx:
                votes.update(row[j].values())
                items.update(row[j])
        summary[label] = counts(n, items, votes)
    return Sample(path, cfg, users, parts, all_items, pd.DataFrame(summary).T,
                  np.asarray(lengths), pop, eligible, dated)


def read_test(sample):
    """Единственное место чтения оценок testRatings, уже после сохранения выдач."""
    keep = set(sample.uids)
    full_items, sub_items, all_y, sub_y = set(), set(), Counter(), Counter()
    selected, n = {}, 0
    for row in rows(sample.path / 'user_ratings.gz'):
        uid = int(row['userId'])
        test, _ = ratings(row['testRatings'])
        n += 1
        all_y.update(test.values())
        full_items.update(test)
        if uid in keep:
            selected[uid] = test
            sub_items.update(test)
            sub_y.update(test.values())
    if set(selected) != keep or n != sample.counts.iloc[0, 0]:
        raise RuntimeError('Состав пользователей изменился между запусками.')
    sel_train = {i for parts in sample.parts for d in parts for i in d}
    totals = []
    for j, (name, ni, ids, y) in enumerate([
        ('все', n, sample.all_train_items | full_items, all_y),
        ('выборка', len(keep), sel_train | sub_items, sub_y)]):
        nt = int(sample.counts.iloc[j]['события'])
        totals.append({'выборка': name, 'пользователи': ni, 'статьи train ∪ test': len(ids),
                       'train': nt, 'test': sum(y.values()), 'всего': nt + sum(y.values()),
                       'единицы test': y[1], 'нули test': y[0]})
    return [selected[u] for u in sample.uids], pd.DataFrame(totals).set_index('выборка')


def clean(text):
    return ' '.join(html.unescape(re.sub(r'<[^>]+>', ' ', text or '')).lower().split())


@dataclass
class Catalog:
    ids: list
    index: dict
    titles: list
    bodies: list
    likes: sp.csr_matrix
    views: sp.csr_matrix
    pop: np.ndarray
    seen: np.ndarray
    popular: np.ndarray
    n_supported: int


def make_catalog(sample):
    cfg = sample.cfg
    freq = Counter(i for h, _, _ in sample.parts for i, y in h.items() if y == 1)
    supported = [i for i in freq if freq[i] >= cfg.min_support]
    # Популярность используется только из H. Порядок ID задаёт разрешение ничьих.
    ids = sorted(sorted(supported, key=lambda i: (-freq[i], i))[:cfg.catalog])
    if len(ids) < max(20, cfg.dim + 2):
        raise ValueError('Слишком мало объектов в H. Проверьте формат ID и min_support.')
    index = {x: j for j, x in enumerate(ids)}
    titles, bodies = [''] * len(ids), [''] * len(ids)
    for row in rows(sample.path / 'item_meta.gz'):
        if not row.get('itemId'):
            continue
        j = index.get(int(row['itemId']))
        if j is not None:
            titles[j] = clean(row['title'])[:200]
            bodies[j] = clean((row.get('content') or '')[:5000])[:1400]
    if not any(titles) or not any(bodies):
        raise ValueError('Нет текстов в выбранном каталоге. Проверьте формат itemId.')
    r, c, val = [], [], []
    for u, (h, _, _) in enumerate(sample.parts):
        for i, y in h.items():
            if i in index and y in (0, 1):
                r.append(u)
                c.append(index[i])
                val.append(y)
    shape = (len(sample.uids), len(ids))
    y = np.asarray(val, np.float32)
    pos = sp.csr_matrix((y, (r, c)), shape=shape)
    pos.eliminate_zeros()
    obs = sp.csr_matrix((np.ones_like(y), (r, c)), shape=shape)
    pop = pos.sum(axis=0).A1
    seen = obs.sum(axis=0).A1
    popular = np.argsort(-pop, kind='stable')
    return Catalog(ids, index, titles, bodies, pos, obs, pop, seen, popular, len(supported))
