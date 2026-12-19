"""Графики и экспорт локальных результатов."""
import csv
import gzip
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display, Image

BLUE, TEAL, ORANGE = '#265782', '#06775F', '#B6591E'


def setup():
    plt.rcParams.update({'font.size': 10, 'axes.titlesize': 11,
                         'axes.titleweight': 'bold', 'axes.titlepad': 10,
                         'axes.spines.right': False, 'axes.spines.top': False,
                         'axes.spines.left': False, 'axes.edgecolor': '#D1D8E0',
                         'text.color': '#172C41', 'xtick.color': '#435568',
                         'ytick.color': '#435568', 'axes.labelcolor': '#435568',
                         'grid.alpha': .25, 'axes.axisbelow': True, 'figure.dpi': 110})


def finish(fig, filename):
    fig.savefig(filename, bbox_inches='tight', dpi=140)
    plt.close(fig)
    display(Image(filename=str(filename), width=990))


def eda(data, filename):
    fig, axs = plt.subplots(1, 3, figsize=(11.4, 3.25), layout='constrained')
    ys = data.counts.iloc[0][['оценка 0', 'оценка 1']].to_numpy(dtype=float)
    ax = axs[0]
    b = ax.bar(['0', '1'], ys / ys.sum(), width=.5, color=(BLUE, TEAL))
    ax.set_ylim(0, 1.05)
    ax.bar_label(b, labels=[f'{p:.1%}' for p in ys/ys.sum()], padding=3)
    ax.set(title='Доли бинарных оценок', xlabel='Оценка')
    ax = axs[1]
    values = np.maximum(1, data.lengths)
    ax.hist(values, bins=np.geomspace(1, values.max()+1, 28), color=BLUE)
    ax.set_xscale('log')
    ax.set(title='Длина истории train', xlabel='События (лог. шкала)', ylabel='Пользователи')
    ax = axs[2]
    popular = np.sort(list(data.popularity.values()))[::-1]
    ax.loglog(np.arange(1, len(popular)+1), popular, color=TEAL, lw=2)
    ax.set(title='Популярность статей', xlabel='Место по числу лайков', ylabel='Лайки')
    for ax in axs:
        ax.grid(axis='y')
    finish(fig, filename)


def compare_filter(stats, candidate, filename):
    fig, axs = plt.subplots(1, 3, figsize=(10.7, 3.05), layout='constrained')
    for ax, col, title, fmt in zip(
            axs, [stats['доля связанных'], stats['средняя длина'], candidate.iloc[:, 1]],
            ['Доля связанных пар', 'Длина i2i-списка', candidate.columns[1] + ' на V'],
            ['.1%', '.1f', '.4f']):
        bars = ax.bar(['До', 'После'], col, width=.58, color=[BLUE, TEAL])
        ax.bar_label(bars, labels=[format(v, fmt) for v in col], padding=3)
        ax.set_ylim(0, max(.0001, col.max()*1.25))
        ax.set_title(title)
        ax.grid(axis='y')
    finish(fig, filename)


def plot_ranking(table, filename):
    fig, axs = plt.subplots(1, 2, figsize=(10.8, 3.75), layout='constrained')
    colors = [BLUE] * (len(table)-1) + [TEAL]
    for j, (ax, metric) in enumerate(zip(axs, ['NDCG@10', 'Recall@10'])):
        values = table[metric]
        bars = ax.barh(range(len(values)), values, color=colors, height=.62)
        ax.set_yticks(range(len(values)), values.index if j == 0 else [''] * len(values))
        ax.tick_params(axis='y', length=0)
        ax.invert_yaxis()
        ax.set_title(metric)
        ax.bar_label(bars, labels=[f'{v:.5f}' for v in values], padding=4, fontsize=9)
        ax.grid(axis='x')
        ax.set_xlim(0, max(.0001, values.max()*1.34))
    finish(fig, filename)


def export_rankings(pairs, pool, recs, folder):
    """Файлы с ID пишутся только в игнорируемый локальный каталог."""
    raw_ids = np.asarray(pool.cat.ids, dtype=np.int64)
    fields = ['src', 'dst', 'ppr', 'title_cos', 'rel', 'keep', 'attr']
    table = pairs[fields].copy()
    table['src'] = raw_ids[table.src]
    table['dst'] = raw_ids[table.dst]
    table = table.sort_values(['src', 'keep', 'attr', 'rel', 'dst'],
                              ascending=[True, False, False, False, True])
    table.to_csv(folder / 'i2i.csv.gz', index=False, float_format='%.9g', compression='gzip')
    with gzip.open(folder / 'top10.csv.gz', 'wt', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['userId', 'rank', 'itemId'])
        for uid, (methods, size) in zip(pool.data.uids, recs):
            for rank, i in enumerate(methods['CatBoost · персонально'], start=1):
                writer.writerow([uid, rank, int(raw_ids[i])])
