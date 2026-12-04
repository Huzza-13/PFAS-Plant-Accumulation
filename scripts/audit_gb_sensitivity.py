import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.utils.parallel import Parallel, delayed

from plot_oof_shap import encoded_shap
from run_lab768_validation import FROZEN_HASH, base_pipeline
from run_models import DESCRIPTORS, FIELD_CAT, FIELD_NUM, IDENTIFIERS, LAB_CAT, LAB_NUM, TARGET
from run_models import load_dataset, metrics, save_csv


ALGORITHM = 'Gradient Boosting'


def fold_prediction(settings, X, y, study, keep, categorical, numeric):
    of_study = study.eq(settings['held_out_study'])
    train, test = keep & ~of_study, keep & of_study
    selected = settings['search'][ALGORITHM]['best_overrides']
    model = base_pipeline(ALGORITHM, categorical, numeric).set_params(**selected)
    model.fit(X.loc[train], y.loc[train])
    prediction = model.predict(X.loc[test])
    prep = model.named_steps['preprocess']
    phi = encoded_shap(model.named_steps['model'], prep.transform(X.loc[test]), ALGORITHM)
    names = [feature for feature, levels in zip(categorical, prep.named_transformers_['categorical'].categories_)
             for _ in levels] + numeric
    assert len(names) == phi.shape[1] - 1
    source = pd.DataFrame({name: phi[:, np.flatnonzero(np.asarray(names) == name)].sum(axis=1) for name in X.columns},
                          index=X.index[test])
    np.testing.assert_allclose(source.sum(axis=1) + phi[:, -1], prediction, atol=1e-9)
    return prediction, source


def compare(scenario, retained, X, y, study, results, categorical, numeric):
    saved = pd.read_csv(results / 'LOSO_predictions.csv', dtype={'Reference': str})
    fold_settings = json.loads((results / 'LOSO_selection_and_tuning.json').read_text(encoding='utf-8'))
    assert saved['Reference'].equals(study)
    np.testing.assert_allclose(saved[TARGET], y, atol=1e-12)
    active = [s for s in fold_settings if (study.eq(s['held_out_study']) & retained).any()]
    runs = Parallel(n_jobs=6, prefer='threads')(
        delayed(fold_prediction)(s, X, y, study, retained, categorical, numeric) for s in active)
    predicted = pd.Series(np.nan, index=X.index)
    for prediction, values in runs:
        predicted.loc[values.index] = prediction
    assert predicted.notna().equals(retained)
    phis = pd.concat([values for _, values in runs]).sort_index()
    baseline, new = saved.loc[retained, 'fixed_model'], predicted.loc[retained]
    observed, by_study = y.loc[retained], study.loc[retained]
    score = []
    for label, pred in [('Primary-model predictions on same records', baseline), ('Sensitivity predictions', new)]:
        error = (observed - pred).pow(2)
        score.append(dict(scenario=scenario, prediction=label, n=len(observed), studies=by_study.nunique(),
                          **metrics(observed, pred), equal_study_RMSE=np.sqrt(error.groupby(by_study).mean().mean())))
    ranks = phis.abs().groupby(by_study).mean().mean().sort_values(ascending=False)
    importance = ranks.to_frame('equal_study_mean_abs_SHAP').rename_axis('predictor').reset_index()
    importance.insert(0, 'rank', np.arange(1, len(importance) + 1))
    importance.insert(0, 'scenario', scenario)
    print(scenario, len(observed), by_study.nunique(), score[-1]['RMSE'], list(ranks.index[:4]), flush=True)
    return score, importance


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('workbook', type=Path)
    parser.add_argument('ledger', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    assert hashlib.sha256(args.workbook.read_bytes()).hexdigest() == FROZEN_HASH
    root = args.output.parent
    labdir, fielddir = root / 'LOSO_model_screen/GB_tuned', root / 'Fig3_GB_LOSO/Field'
    basedir = root / 'FigS5_GB_LOSO/Base'
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    lab, X, y, _ = load_dataset(args.workbook, 'Lab model', LAB_CAT, LAB_NUM)
    ledger = pd.read_csv(args.ledger, dtype=str, keep_default_na=False)
    ledger = ledger.loc[ledger.sheet.eq('Lab model') & ledger.final_row.ne('')].copy()
    ledger['Excel_row'] = ledger['final_row'].astype(int)
    ledger = lab[['Excel_row', *IDENTIFIERS]].merge(ledger, on='Excel_row', validate='one_to_one')
    assert ledger['Reference'].equals(ledger['study'])
    assert ledger['PFASs Name'].equals(ledger['compound'])

    flags = (ledger.status.isin(['Restored with prior estimate', 'Restored with source proxy']) |
             ledger.study.isin(['3', '15', '28']))
    reported_high = X['SOM'].eq(31.5)
    assert flags.sum() == 175 and reported_high.sum() == 20 and not (flags & reported_high).any()
    kept = ~(flags | reported_high)
    flags_detail = ledger[['Excel_row', 'study', 'compound', 'status', 'source_location']].copy()
    flags_detail['Nonverified_or_proxy_inputs'] = flags
    flags_detail['Source_reported_31_5_percent_SOM'] = reported_high
    save_csv(flags_detail.loc[flags | reported_high], out, 'Lab_sensitivity_flagged_rows.csv')
    alternate = X.copy()
    alternate.loc[reported_high, 'SOM'] /= 10
    all_lab = pd.Series(True, index=X.index)
    field, fX, fy, _ = load_dataset(args.workbook, 'Field model', FIELD_CAT, FIELD_NUM)
    keep_field = field['Reference'].ne('Che et al., 2024')
    assert keep_field.sum() == 1061
    base_num = [column for column in LAB_NUM if column not in DESCRIPTORS]
    keep_lab = lab['Reference'].ne(lab['Reference'].value_counts().idxmax())
    assert keep_lab.sum() == 640
    jobs = [('Lab: omit largest study', keep_lab, X, y, lab['Reference'], labdir, LAB_CAT, LAB_NUM),
            ('Lab: report 31.5 as g/kg', all_lab, alternate, y, lab['Reference'], labdir, LAB_CAT, LAB_NUM),
            ('Lab: omit flagged inputs (full)', kept, X, y, lab['Reference'], labdir, LAB_CAT, LAB_NUM),
            ('Lab: omit flagged inputs (base)', kept, X[LAB_CAT + base_num], y, lab['Reference'], basedir, LAB_CAT, base_num),
            ('Field: omit largest study', keep_field, fX, fy, field['Reference'], fielddir, FIELD_CAT, FIELD_NUM)]
    metrics_rows, ranks = [], []
    for job in jobs:
        score, importance = compare(*job)
        metrics_rows.extend(score)
        ranks.append(importance)
    save_csv(pd.DataFrame(metrics_rows), out, 'GB_sensitivity_performance.csv')
    save_csv(pd.concat(ranks, ignore_index=True), out, 'GB_sensitivity_SHAP_ranks.csv')
    assert hashlib.sha256(args.workbook.read_bytes()).hexdigest() == FROZEN_HASH


if __name__ == '__main__':
    main()
