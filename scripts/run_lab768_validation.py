import json

from joblib import dump, parallel_backend
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut, ParameterSampler
from sklearn.utils.parallel import Parallel, delayed

from compare_tuned_models import lgb_candidates, xgb_candidates
from run_models import IDENTIFIERS, LAB_CAT, LAB_NUM, SCREEN, SEARCH_SPACE, SEED, TARGET
from run_models import load_dataset, make_pipeline, metrics, save_csv


FROZEN_HASH = '79902bf7e9073edbf76d510ef6b216adddde3ff9bd487aa9a5e31cef9a9022c8'
N_CANDIDATES = 40
LOSO_CANDIDATES = 12


def candidate_settings(name):
    if name == 'LightGBM':
        settings = lgb_candidates(SEED, N_CANDIDATES - 1)
    elif name == 'XGBoost':
        # Sample from the prior original and expanded search, retaining varied tree depths.
        pool = xgb_candidates(SEED, 24)
        rng = np.random.default_rng(SEED)
        indices = np.r_[np.arange(12), rng.choice(np.arange(24, len(pool)), N_CANDIDATES - 13, replace=False)]
        settings = [pool[index] for index in indices]
    else:
        space = SEARCH_SPACE[name].copy()
        if name == 'Random Forest':
            space.update(n_estimators=[200, 300, 500], min_samples_leaf=[1, 2, 4, 8],
                         max_features=[0.6, 0.85, 1.0])
        else:
            space.update(n_estimators=[150, 250, 400, 600], learning_rate=[0.02, 0.04, 0.07],
                         max_leaf_nodes=[7, 15, 25], max_depth=[2, 3, 4], min_samples_leaf=[2, 5, 10])
        settings = list(ParameterSampler({f'model__{k}': v for k, v in space.items()},
                                         n_iter=N_CANDIDATES - 1, random_state=SEED))
    # The empty override keeps the exact initial candidate in the search.
    return [{}, *settings]


def select_candidates(name, count):
    candidates = candidate_settings(name)
    indices = np.linspace(0, len(candidates) - 1, count, dtype=int)
    return [candidates[index] for index in indices]


def base_pipeline(name, categorical=LAB_CAT, numeric=LAB_NUM):
    model = clone(SCREEN[name])
    if 'n_jobs' in model.get_params():
        model.set_params(n_jobs=1)
    return make_pipeline(model, categorical, numeric)


def screen_in_training(name, X, y, splits):
    prediction = np.empty(len(y))
    pipe = base_pipeline(name)
    for train, test in splits:
        prediction[test] = clone(pipe).fit(X.iloc[train], y.iloc[train]).predict(X.iloc[test])
    return name, metrics(y, prediction)['RMSE']


def tuned_model(name, X, y, splits, jobs, count=N_CANDIDATES, categorical=LAB_CAT, numeric=LAB_NUM):
    search = GridSearchCV(base_pipeline(name, categorical, numeric),
                          [{key: [value] for key, value in candidate.items()}
                           for candidate in select_candidates(name, count)],
                          cv=splits, scoring='neg_root_mean_squared_error', n_jobs=jobs, error_score='raise')
    with parallel_backend('threading'):
        search.fit(X, y)
    return search


def check_groups(splits, groups):
    test_counts = np.zeros(len(groups), dtype=int)
    for train, test in splits:
        assert set(groups.iloc[train]).isdisjoint(groups.iloc[test])
        test_counts[test] += 1
    assert np.all(test_counts == 1)


def outer_validation(mode, winner, data, X, y, groups, jobs, output, categorical=LAB_CAT, numeric=LAB_NUM):
    loso = mode == 'LOSO'
    outer = LeaveOneGroupOut() if loso else GroupKFold(5)
    splits = list(outer.split(X, y, groups))
    check_groups(splits, groups)
    source = data[['Excel_row', *IDENTIFIERS, TARGET]].copy()
    details, scores = [], []
    stages = {'fixed_model': 'Fixed screening winner', 'training_mean': 'Training mean'}
    source['fold'] = 0
    if not loso:
        stages['full_workflow'] = 'Nested algorithm selection'
        source['full_workflow_algorithm'] = ''
    for column in stages:
        source[column] = np.nan
    for fold, (train, test) in enumerate(splits, 1):
        x_train, y_train, g_train = X.iloc[train], y.iloc[train], groups.iloc[train]
        inner = list(GroupKFold(4).split(x_train, y_train, g_train))
        check_groups(inner, g_train)
        inner_screen = {} if loso else dict(Parallel(n_jobs=min(jobs, 4), prefer='threads')(
            delayed(screen_in_training)(name, x_train, y_train, inner) for name in SCREEN))
        fold_winner = winner if loso else min(inner_screen, key=inner_screen.get)
        searched = {name: tuned_model(name, x_train, y_train, inner, jobs,
                                      count=LOSO_CANDIDATES if loso else N_CANDIDATES,
                                      categorical=categorical, numeric=numeric)
                    for name in dict.fromkeys((winner, fold_winner))}
        predicted = {name: search.predict(X.iloc[test]) for name, search in searched.items()}
        source.loc[test, 'fold'] = fold
        algorithms = {'fixed_model': winner, 'training_mean': None}
        if not loso:
            source.loc[test, 'full_workflow_algorithm'] = fold_winner
            algorithms['full_workflow'] = fold_winner
        for column, algorithm in algorithms.items():
            pred = np.repeat(y_train.mean(), len(test)) if algorithm is None else predicted[algorithm]
            source.loc[test, column] = np.asarray(pred, dtype=np.float64)
            fold_studies = data['Reference'].iloc[test]
            result = dict(mode=mode, analysis=stages[column], fold=fold, model=algorithm or 'Training mean',
                          held_out_study=fold_studies.iat[0] if loso else '', n_train=len(train),
                          n_test=len(test), test_studies=fold_studies.nunique(), **metrics(y.iloc[test], pred))
            scores.append(result)
        details.append({'fold': fold, 'n_train': len(train), 'n_test': len(test),
                        'held_out_study': scores[-1]['held_out_study'], 'inner_screen_oof_RMSE': inner_screen,
                        'selected_algorithm': fold_winner,
                        'search': {name: {'inner_mean_RMSE': -search.best_score_,
                                          'candidate_count': len(search.cv_results_['params']),
                                          'best_overrides': search.best_params_} for name, search in searched.items()}})
        fixed_score = metrics(y.iloc[test], predicted[winner])['RMSE']
        print(f'{mode} {fold}/{len(splits)} | {fold_winner} | fixed-model RMSE {fixed_score:.3f}', flush=True)
    assert np.isfinite(source[list(stages)].to_numpy()).all()
    assert (source['fold'] > 0).all()
    save_csv(source, output, f'{mode}_predictions.csv')
    save_csv(pd.DataFrame(scores), output, f'{mode}_fold_metrics.csv')
    (output / f'{mode}_selection_and_tuning.json').write_text(json.dumps(details, indent=2), encoding='utf-8')
    summary = []
    reference = data['Reference']
    for key, label in stages.items():
        residual = y - source[key]
        study_mse = residual.pow(2).groupby(reference).mean()
        study_mae = residual.abs().groupby(reference).mean()
        summary.append(dict(validation=mode, analysis=label, n=len(y), studies=reference.nunique(),
                            **metrics(y, source[key]), equal_study_RMSE=float(np.sqrt(study_mse.mean())),
                            equal_study_MAE=float(study_mae.mean())))
    save_csv(pd.DataFrame(summary), output, f'{mode}_summary.csv')
