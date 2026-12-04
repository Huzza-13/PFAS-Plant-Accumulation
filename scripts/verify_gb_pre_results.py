import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from plot_fig3_loso import read_predictions
from run_lab768_validation import FROZEN_HASH, LOSO_CANDIDATES, check_groups, select_candidates
from run_models import DESCRIPTORS, FIELD_CAT, FIELD_NUM, IDENTIFIERS, LAB_CAT, LAB_NUM, SCREEN, TARGET
from run_models import load_dataset, metrics, save_csv


def verify_source(data, ledger, sheet, numeric):
    source = ledger.loc[ledger.sheet.eq(sheet) & ledger.final_row.ne('')].copy()
    source['Excel_row'] = source['final_row'].astype(int)
    source = source.set_index('Excel_row').loc[data.Excel_row].reset_index()
    assert source.shape[0] == len(data) and source.Excel_row.is_unique
    assert source.doi.ne('').all() and source.source_location.ne('').all()
    assert source.study.equals(data.Reference) and source.compound.equals(data['PFASs Name'])
    pairs = {'final_pH': 'Soil pH', 'final_SOM': 'SOM', 'final_exposure': numeric[2]}
    if sheet == 'Lab model':
        pairs.update(final_duration='Growth Duration', final_temperature='Growth Temperature')
    for key, column in pairs.items():
        np.testing.assert_allclose(data[column], pd.to_numeric(source[key]), atol=1e-12)
    np.testing.assert_allclose(data[TARGET], np.log10(pd.to_numeric(source.final_plant_ng_g_dw)), atol=1e-12)
    assert data['Soil pH'].between(0, 14).all() and data['SOM'].between(0, 100).all()
    assert data[numeric[2]].gt(0).all()
    duplicate = data.drop(columns='Excel_row').duplicated(keep=False)
    if sheet == 'Lab model':
        assert data['Exposure Concentration'].le(2000).all()
        assert data.loc[duplicate, 'Excel_row'].tolist() == [30, 32, 149, 156]
        assert source.loc[duplicate, 'source_sample'].nunique() == 4
    else:
        assert not duplicate.any()
        np.testing.assert_allclose(data[TARGET], np.log10(data['PFASs concentration (ng/g dw)']), atol=1e-12)
    return source


def verify_model(data, X, y, results, shap_dir, dataset):
    prediction = read_predictions(results, data)
    study = data.Reference
    settings = json.loads((results / 'LOSO_selection_and_tuning.json').read_text(encoding='utf-8'))
    valid = select_candidates('Gradient Boosting', LOSO_CANDIDATES)
    diagnostics = []
    for s in settings:
        held = study.eq(s['held_out_study'])
        assert held.equals(prediction.fold.eq(s['fold'])) and held.sum() == s['n_test']
        assert (~held).sum() == s['n_train']
        inner = study.loc[~held]
        check_groups(list(GroupKFold(4).split(X.loc[~held], y.loc[~held], inner)), inner)
        assert s['selected_algorithm'] == 'Gradient Boosting'
        search = s['search']['Gradient Boosting']
        assert search['candidate_count'] == LOSO_CANDIDATES and search['best_overrides'] in valid
        np.testing.assert_allclose(prediction.loc[held, 'training_mean'], y.loc[~held].mean(), atol=1e-12)
        unseen = ~data['PFASs Name'].loc[held].isin(data['PFASs Name'].loc[~held])
        diagnostics.append({'dataset': dataset, 'held_out_study': s['held_out_study'], 'n': s['n_test'],
                            'n_records_of_unseen_PFAS': int(unseen.sum()),
                            **metrics(y.loc[held], prediction.loc[held, 'fixed_model']),
                            'mean_baseline_RMSE': metrics(y.loc[held], prediction.loc[held, 'training_mean'])['RMSE']})
    points = pd.read_csv(shap_dir / f'{dataset}_LOSO_SHAP_points.csv', dtype={'Reference': str})
    keys = ['Excel_row', *IDENTIFIERS, 'fold']
    pd.testing.assert_frame_equal(points[keys], prediction[keys])
    contributions = points[[f'SHAP__{name}' for name in X.columns]]
    np.testing.assert_allclose(contributions.sum(axis=1) + points['SHAP_base_value'], prediction['fixed_model'], atol=1e-9)
    scores = contributions.abs().groupby(study).mean().mean()
    rank = pd.read_csv(shap_dir / f'{dataset}_LOSO_SHAP_ranking.csv').set_index('feature')
    np.testing.assert_allclose(scores[[f'SHAP__{name}' for name in rank.index]], rank.mean_abs_SHAP, atol=1e-12)
    for name in ('fixed_model', 'training_mean'):
        print(dataset, name, metrics(y, prediction[name]), flush=True)
    print(dataset, 'max SHAP reconstruction deviation', abs(contributions.sum(axis=1) + points['SHAP_base_value'] - prediction['fixed_model']).max(), flush=True)
    return prediction, points, pd.DataFrame(diagnostics)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('frozen', type=Path)
    parser.add_argument('ledger', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    root = args.output.parent
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    assert hashlib.sha256(args.frozen.read_bytes()).hexdigest() == FROZEN_HASH
    ledger = pd.read_csv(args.ledger, dtype=str, keep_default_na=False)
    shap_dir = root / 'Fig3_GB_LOSO'
    configuration = [('Lab', LAB_CAT, LAB_NUM, root / 'LOSO_model_screen/GB_tuned', 768, 21, 21),
                     ('Field', FIELD_CAT, FIELD_NUM, shap_dir / 'Field', 1543, 8, 16)]
    datasets, sources, predictions, shap_data, diagnostics = {}, {}, {}, {}, []
    for dataset, categorical, numeric, results, n, studies, compounds in configuration:
        sheet = f'{dataset} model'
        data, X, y, _ = load_dataset(args.frozen, sheet, categorical, numeric)
        assert (len(data), data.Reference.nunique(), data['PFASs Name'].nunique()) == (n, studies, compounds)
        datasets[dataset] = data
        sources[dataset] = verify_source(data, ledger, sheet, numeric)
        predictions[dataset], shap_data[dataset], folds = verify_model(data, X, y, results, shap_dir, dataset)
        diagnostics.append(folds)
    save_csv(pd.concat(diagnostics, ignore_index=True), out, 'Lab_Field_LOSO_diagnostics.csv')

    # Screening and tuning use the same study-level outer folds.
    screening = pd.read_csv(root / 'LOSO_model_screen/Lab_LOSO_four_algorithm_predictions.csv', dtype={'Reference': str})
    keys = ['Excel_row', *IDENTIFIERS, TARGET, 'fold']
    pd.testing.assert_frame_equal(screening[keys], predictions['Lab'][keys])
    s3 = pd.read_csv(root / 'LOSO_model_screen/Lab_LOSO_four_algorithm_summary.csv').set_index('Algorithm')
    for name in SCREEN:
        for key, value in metrics(screening[TARGET], screening[name]).items():
            np.testing.assert_allclose(value, s3.loc[name, key], atol=1e-12)
    assert s3.RMSE.idxmin() == 'Gradient Boosting'
    s7 = pd.read_csv(root / 'FigS5_GB_LOSO/Fig_S5_LOSO_predictions.csv', dtype={'Reference': str})
    pd.testing.assert_frame_equal(s7[keys], predictions['Lab'][keys])
    np.testing.assert_allclose(s7['Base + molecular descriptors'], predictions['Lab'].fixed_model, atol=1e-12)
    for name in ['Base', 'Base + molecular descriptors']:
        print('S5', name, metrics(s7[TARGET], s7[name]), flush=True)

    shared = set(datasets['Lab']['PFASs Name']) & set(datasets['Field']['PFASs Name'])
    assert len(shared) == 12
    lab_chem = datasets['Lab'].groupby('PFASs Name')[DESCRIPTORS].mean().loc[sorted(shared)]
    field_chem = datasets['Field'].groupby('PFASs Name')[DESCRIPTORS].mean().loc[sorted(shared)]
    np.testing.assert_allclose(lab_chem, field_chem, atol=1e-10)
    shared_summary = []
    molecular = [f'SHAP__{name}' for name in DESCRIPTORS]
    for name, points in shap_data.items():
        common = points.loc[points['PFASs Name'].isin(shared)].copy()
        for col in molecular:
            common[col] = common[col].abs()
        means = common.groupby('PFASs Name')[molecular].mean().mean()
        for col, score in means.sort_values(ascending=False).items():
            shared_summary.append(dict(dataset=name, compound_count=len(shared),
                                       descriptor=col.removeprefix('SHAP__'), mean_abs_SHAP=score))
    save_csv(pd.DataFrame(shared_summary), out, 'GB_LOSO_SHAP_12_shared_compounds.csv')

    lab = shap_data['Lab']
    tissue_name = {0: 'Root', 1: 'Stem/shoot', 2: 'Leaf', 3: 'Fruit/seed'}
    tissue_summary = []
    for code, q in lab.groupby('Plant tissue group classify'):
        cols = [f'SHAP__{k}' for k in LAB_NUM]
        score = q[cols].abs().groupby(q['Reference']).mean().mean().sort_values(ascending=False)
        for rank, (feature, value) in enumerate(score.items(), 1):
            tissue_summary.append({'tissue_group': tissue_name[code], 'n_obs': len(q), 'n_studies': q.Reference.nunique(),
                                   'predictor': feature.removeprefix('SHAP__'), 'rank': rank, 'mean_abs_SHAP': value})
    save_csv(pd.DataFrame(tissue_summary), out, 'Lab_tissue_GB_LOSO_SHAP.csv')
    print('All source keys, fold identities, baseline means, predictions, parameter choices, and SHAP checks passed.', flush=True)


if __name__ == '__main__':
    main()
