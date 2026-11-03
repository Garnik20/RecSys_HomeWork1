from dataclasses import dataclass
from pathlib import Path
import gzip
import hashlib
import json
import urllib.request
import numpy as np
import pandas as pd
from scipy import sparse

SOURCE = 'https://nijianmo.github.io/amazon/index.html'
DOWNLOAD_URL = ('https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/'
                'categoryFilesSmall/Digital_Music_5.json.gz')
SHA256 = '703f60f74bf1967a75cbb3033532172eeb21139d4df04ec5fe44a7eb8d7fde58'


def load_data(cache_dir, catalogue_size=5500):
    path = Path(cache_dir).expanduser() / 'Digital_Music_5.json.gz'
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temporary = path.with_suffix('.part')
        urllib.request.urlretrieve(DOWNLOAD_URL, temporary)
        temporary.replace(path)
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != SHA256:
        raise ValueError(f'Data checksum differs: {actual}; do not silently change the data.')
    rows = []
    with gzip.open(path, 'rt', encoding='utf-8') as source:
        for line in source:
            r = json.loads(line)
            rows.append((r.get('reviewerID'), r.get('asin'), r.get('overall'), r.get('unixReviewTime')))
    raw = pd.DataFrame(rows, columns=['user', 'item', 'rating', 'timestamp'])
    missing = raw.isna().sum().to_dict()
    clean = raw.dropna().copy()
    clean['rating'] = pd.to_numeric(clean.rating, errors='coerce')
    clean['timestamp'] = pd.to_numeric(clean.timestamp, errors='coerce')
    clean = clean[clean.rating.between(1, 5) & (clean.timestamp > 0)].copy()
    clean['timestamp'] = clean.timestamp.astype('int64')
    valid_rows = len(clean)
    clean = clean.sort_values(['timestamp', 'user', 'item'], kind='stable')
    clean = clean.drop_duplicates(['user', 'item'], keep='first').reset_index(drop=True)
    t1 = int(clean.timestamp.quantile(.70))
    t2 = int(clean.timestamp.quantile(.85))
    popularity = clean.loc[clean.timestamp < t1, 'item'].value_counts()
    catalogue = (popularity.rename_axis('item').reset_index(name='count')
                 .sort_values(['count', 'item'], ascending=[False, True]).head(catalogue_size).item)
    selected = clean[clean.item.isin(catalogue)].copy()
    assert 100_000 <= len(selected) <= 2_000_000
    assert selected.user.nunique() >= 1000 and selected.item.nunique() >= 1000
    train = selected[selected.timestamp < t1].copy()
    validation = selected[(selected.timestamp >= t1) & (selected.timestamp < t2)].copy()
    test = selected[selected.timestamp >= t2].copy()
    user_ids = sorted(train.user.unique())
    item_ids = sorted(train.item.unique())
    users, items = dict(zip(user_ids, range(len(user_ids)))), dict(zip(item_ids, range(len(item_ids))))
    for frame in (train, validation, test, selected):
        frame['user_idx'] = frame.user.map(users).fillna(-1).astype(int)
        frame['item_idx'] = frame.item.map(items).fillna(-1).astype(int)
    audit = {
        'source': SOURCE, 'download': DOWNLOAD_URL, 'sha256': actual,
        'raw_interactions': len(raw), 'raw_users': int(raw.user.nunique()),
        'raw_items': int(raw.item.nunique()), 'missing': missing,
        'invalid_or_missing_rows': len(raw) - valid_rows,
        'removed_repeated_pairs': valid_rows - len(clean),
        'deduplicated_interactions': len(clean),
        'selected_interactions': len(selected), 'selected_users': int(selected.user.nunique()),
        'selected_items': int(selected.item.nunique()), 'train_users': len(users),
        'train_cutoff_utc': str(pd.to_datetime(t1, unit='s', utc=True)),
        'test_cutoff_utc': str(pd.to_datetime(t2, unit='s', utc=True)),
        'train_rows': len(train), 'validation_rows': len(validation), 'test_rows': len(test),
        'validation_cold_user_rows': int((validation.user_idx < 0).sum()),
        'test_cold_user_rows': int((test.user_idx < 0).sum()),
    }
    return {'raw': raw, 'clean': clean, 'selected': selected, 'train': train,
            'validation': validation, 'test': test, 't1': t1, 't2': t2,
            'user_ids': user_ids, 'item_ids': item_ids, 'audit': audit}


class PrefixLookup:
    """Return counts and sums at timestamps STRICTLY before a query timestamp."""
    BASE = 10_000_000_000

    def __init__(self, frame, entity):
        grouped = (frame.groupby([entity, 'timestamp'], sort=True).rating
                   .agg(['count', 'sum']).reset_index())
        self.keys = (grouped[entity].to_numpy(dtype=np.int64) * self.BASE
                     + grouped.timestamp.to_numpy())
        self.entity = grouped[entity].to_numpy()
        self.counts = grouped.groupby(entity)['count'].cumsum().to_numpy()
        self.sums = grouped.groupby(entity)['sum'].cumsum().to_numpy()

    def query(self, ids, times):
        keys = np.asarray(ids, dtype=np.int64) * self.BASE + times
        positions = np.searchsorted(self.keys, keys, side='left') - 1
        safe = np.maximum(positions, 0)
        valid = (positions >= 0) & (self.entity[safe] == ids)
        return np.where(valid, self.counts[safe], 0), np.where(valid, self.sums[safe], 0.)


class HistoryFeatures:
    """Metadata: causal activity, mean past rating, item popularity, calendar month.

    The source timestamps are interaction metadata. User/item behavioural metadata
    are derived only from prefix history; no review text, votes or future snapshots.
    """
    def __init__(self, frame, n_users, n_items, cutoff):
        self.n_users, self.n_items, self.cutoff = n_users, n_items, cutoff
        self.user_history = PrefixLookup(frame, 'user_idx')
        self.item_history = PrefixLookup(frame, 'item_idx')
        self.activity_edges = np.array([1, 3, 10, 30, 100])
        self.rating_edges = np.array([2, 3, 3.5, 4, 4.5])
        self.popularity_edges = np.array([1, 3, 10, 30, 100, 300])
        self.activity_offset = n_users + n_items
        self.rating_offset = self.activity_offset + len(self.activity_edges) + 1
        self.popularity_offset = self.rating_offset + len(self.rating_edges) + 1
        self.month_offset = self.popularity_offset + len(self.popularity_edges) + 1
        self.n_features = self.month_offset + 12

    def encode(self, users, items, times, metadata=True):
        users, items, times = np.asarray(users), np.asarray(items), np.asarray(times)
        if not metadata:
            return np.column_stack([users, self.n_users + items])
        count, total = self.user_history.query(users, times)
        popularity, _ = self.item_history.query(items, times)
        # A fixed prior 3.0 avoids even an aggregate look-ahead during training.
        mean = (total + 5 * 3.) / (count + 5)
        month = times.astype('datetime64[s]').astype('datetime64[M]').astype(int) % 12
        return np.column_stack([
            users, self.n_users + items,
            self.activity_offset + np.digitize(count, self.activity_edges),
            self.rating_offset + np.digitize(mean, self.rating_edges),
            self.popularity_offset + np.digitize(popularity, self.popularity_edges),
            self.month_offset + month]).astype(np.int64)

    def at_cutoff(self, users, metadata=True):
        items = np.arange(self.n_items)
        uf = self.encode(users, np.zeros(len(users), dtype=int),
                         np.full(len(users), self.cutoff), metadata)
        it = self.encode(np.zeros(len(items), dtype=int), items,
                         np.full(len(items), self.cutoff), metadata)
        return (uf[:, [0, 2, 3, 5]], it[:, [1, 4]]) if metadata else (uf[:, [0]], it[:, [1]])


@dataclass
class TrainingData:
    frame: pd.DataFrame
    n_users: int
    n_items: int
    cutoff: int

    def __post_init__(self):
        self.frame = self.frame[self.frame.user_idx >= 0].copy().reset_index(drop=True)
        assert self.frame.timestamp.max() < self.cutoff
        assert not self.frame.duplicated(['user_idx', 'item_idx']).any()
        self.observed = self.matrix(np.ones(len(self.frame)))
        self.positive = self.matrix((self.frame.rating.to_numpy() >= 4).astype(float))
        self.positive.eliminate_zeros()
        self.features = HistoryFeatures(self.frame, self.n_users, self.n_items, self.cutoff)

    def matrix(self, values):
        return sparse.csr_matrix((np.asarray(values, dtype=float),
                                  (self.frame.user_idx, self.frame.item_idx)),
                                 shape=(self.n_users, self.n_items))


def make_training(split, final=False):
    frame = pd.concat([split['train'], split['validation']], ignore_index=True) if final else split['train']
    return TrainingData(frame, len(split['user_ids']), len(split['item_ids']),
                        split['t2'] if final else split['t1'])
