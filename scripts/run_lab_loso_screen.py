import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.utils.parallel import Parallel, delayed
import xgboost

from run_lab768_validation import FROZEN_HASH, base_pipeline, check_groups, outer_validation
from run_models import DESCRIPTORS, IDENTIFIERS, LAB_CAT, LAB_NUM, SCREEN, TARGET, load_dataset, metrics, save_csv


def predict_fold(name, fold, train, test, X, y):
    model = base_pipeline(name).fit(X.iloc[train], y.iloc[train])
    return name, fold, test, model.predict(X.iloc[test]).astype(float)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('workbook', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--jobs', type=int, default=6)
    parser.add_argument('--tune', choices=SCREEN)
    parser.add_argument('--without-molecular-descriptors', action='store_true')
    args = parser.parse_args()
    if args.without_molecular_descriptors and not args.tune:
        parser.error('--without-molecular-descriptors requires --tune')
    assert hashlib.sha256(args.workbook.read_bytes()).hexdigest() == FROZEN_HASH
    assert xgboost.__version__ == '2.1.4'
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    numeric = [feature for feature in LAB_NUM if feature not in DESCRIPTORS] if args.without_molecular_descriptors else LAB_NUM
    data, X, y, _ = load_dataset(args.workbook, 'Lab model', LAB_CAT, numeric)
    study = data['Reference']
    assert len(data) == 768 and study.nunique() == 21
    if args.tune:
        outer_validation('LOSO', args.tune, data, X, y, study, args.jobs, out, numeric=numeric)
        assert hashlib.sha256(args.workbook.read_bytes()).hexdigest() == FROZEN_HASH
        return
    splits = list(LeaveOneGroupOut().split(X, y, study))
    check_groups(splits, study)
    predictions = data[['Excel_row', *IDENTIFIERS, TARGET]].copy()
    predictions['fold'] = 0
    for name in SCREEN:
        predictions[name] = np.nan
    scores = []
    jobs = (delayed(predict_fold)(name, fold, train, test, X, y)
            for fold, (train, test) in enumerate(splits, 1) for name in SCREEN)
    for name, fold, test, pred in Parallel(n_jobs=args.jobs, prefer='threads', return_as='generator')(jobs):
        assert predictions.loc[test, name].isna().all()
        predictions.loc[test, 'fold'] = fold
        predictions.loc[test, name] = pred
        scores.append({'Algorithm': name, 'fold': fold, 'study': study.iloc[test[0]], 'n': len(test),
                       **metrics(y.iloc[test], pred)})
    assert np.isfinite(predictions[list(SCREEN)].to_numpy()).all()
    assert (predictions['fold'] > 0).all()

    report = []
    fold_scores = pd.DataFrame(scores)
    winners = Counter(fold_scores.loc[fold_scores.groupby('fold')['RMSE'].idxmin(), 'Algorithm'])
    for name in SCREEN:
        residual = y - predictions[name]
        report.append({'Algorithm': name, 'n': len(y), 'studies': study.nunique(), **metrics(y, predictions[name]),
                       'equal_study_RMSE': float(np.sqrt(residual.pow(2).groupby(study).mean().mean())),
                       'equal_study_MAE': float(residual.abs().groupby(study).mean().mean()),
                       'studies_with_lowest_RMSE': winners[name]})
    summary = pd.DataFrame(report).sort_values('RMSE')
    save_csv(summary, out, 'Lab_LOSO_four_algorithm_summary.csv')
    save_csv(fold_scores, out, 'Lab_LOSO_four_algorithm_by_study.csv')
    save_csv(predictions, out, 'Lab_LOSO_four_algorithm_predictions.csv')
    settings = {'dataset_sha256': FROZEN_HASH, 'xgboost_version': xgboost.__version__, 'n': len(y),
                'outer_grouping': 'study', 'outer_folds': len(splits), 'comparison': 'fixed screening configurations',
                'selection_metric': 'pooled out-of-study RMSE',
                'settings': {name: base_pipeline(name).named_steps['model'].get_params() for name in SCREEN}}
    (out / 'screening_provenance.json').write_text(json.dumps(settings, indent=2, default=str), encoding='utf-8')
    assert hashlib.sha256(args.workbook.read_bytes()).hexdigest() == FROZEN_HASH
    print(summary.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
