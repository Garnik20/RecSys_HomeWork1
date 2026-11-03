import gc
import json
from pathlib import Path
import time
import pandas as pd
from models import ItemKNN, ImplicitALS, EASE, FactorizationMachine, CustomImplicitALS
from evaluation import evaluate, ground_truth, recommend

SEED = 42
BASE_ALS = {'factors': 24, 'alpha': 10., 'epochs': 8, 'seed': SEED}
SEARCH = {
    'ItemKNN': [{'k': 50, 'shrinkage': 10.}, {'k': 150, 'shrinkage': 10.}],
    'iALS': [dict(BASE_ALS, regularization=r) for r in [.3, 3.]],
    'EASE': [{'regularization': r} for r in [50., 300.]],
    'FM': [{'factors': 16, 'learning_rate': lr, 'regularization': 1e-5,
            'epochs': 8, 'metadata': True, 'seed': SEED} for lr in [.003, .01]],
}
CLASSES = {'ItemKNN': ItemKNN, 'iALS': ImplicitALS, 'EASE': EASE,
           'FM': FactorizationMachine, 'Custom iALS': CustomImplicitALS,
           'FM IDs only (ablation)': FactorizationMachine}


def validation_search(training, validation, output_dir):
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    truth = ground_truth(validation)
    trials, selected = [], {}
    spaces = dict(SEARCH)
    for name in ['ItemKNN', 'iALS', 'EASE', 'FM', 'Custom iALS']:
        if name == 'Custom iALS':
            # Exact baseline capacity, confidence, regularization and epoch count.
            spaces[name] = [dict(selected['iALS'], half_life_days=h,
                                 tau=1., prior_strength=10.) for h in [180., 730.]]
        best_score = -float('inf')
        for parameters in spaces[name]:
            print(f'Validation: {name} {parameters}', flush=True)
            started = time.perf_counter()
            model = CLASSES[name](**parameters).fit(training)
            fit_seconds = time.perf_counter() - started
            started = time.perf_counter()
            metrics = evaluate(model, training, truth)
            row = {'model': name, 'parameters': parameters, 'fit_seconds': fit_seconds,
                   'evaluation_seconds': time.perf_counter() - started, **metrics}
            trials.append(row)
            print({key: round(metrics[key], 6) for key in ['NDCG@10', 'Recall@10']}, flush=True)
            if metrics['NDCG@10'] > best_score:
                best_score = metrics['NDCG@10']
                selected[name] = dict(parameters)
            pd.DataFrame(trials).to_csv(destination / 'validation_trials.csv', index=False)
            (destination / 'selected_parameters.json').write_text(
                json.dumps(selected, indent=2), encoding='utf-8')
            del model
            gc.collect()
    selected['FM IDs only (ablation)'] = dict(selected['FM'], metadata=False)
    (destination / 'selected_parameters.json').write_text(json.dumps(selected, indent=2), encoding='utf-8')
    (destination / 'search_space.json').write_text(json.dumps(spaces, indent=2), encoding='utf-8')
    return pd.DataFrame(trials), selected


def final_comparison(training, test, selected, output_dir):
    destination = Path(output_dir)
    truth = ground_truth(test)
    rows, samples = [], []
    example_users = sorted(truth)[:3]
    for name, parameters in selected.items():
        print(f'Final train+validation: {name}', flush=True)
        started = time.perf_counter()
        model = CLASSES[name](**parameters).fit(training)
        fit_seconds = time.perf_counter() - started
        started = time.perf_counter()
        metrics = evaluate(model, training, truth)
        rows.append({'model': name, **metrics, 'fit_seconds': fit_seconds,
                     'evaluation_seconds': time.perf_counter() - started,
                     'parameters': json.dumps(parameters, ensure_ascii=False)})
        for user, items in zip(example_users, recommend(model, training, example_users)):
            samples.append({'model': name, 'user_idx': user, 'top10_item_idx': items.tolist(),
                            'relevant_item_idx': truth[user].tolist()})
        if hasattr(model, 'loss_history'):
            (destination / ('fm_loss_ids.json' if not parameters['metadata'] else 'fm_loss_meta.json')).write_text(
                json.dumps(model.loss_history), encoding='utf-8')
        print({key: round(metrics[key], 6) for key in ['NDCG@10', 'Recall@10']}, flush=True)
        pd.DataFrame(rows).to_csv(destination / 'test_results.csv', index=False)
        (destination / 'recommendation_examples.json').write_text(json.dumps(samples, indent=2), encoding='utf-8')
        del model
        gc.collect()
    return pd.DataFrame(rows), samples
