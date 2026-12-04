import argparse
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost

from plot_fig3_loso import make_main_figure, numeric_beeswarm, read_predictions, save_figure
from plot_revision_figures import DISPLAY, importance, tag
from run_lab768_validation import FROZEN_HASH, base_pipeline
from run_models import FIELD_CAT, FIELD_NUM, IDENTIFIERS, LAB_CAT, LAB_NUM, TARGET
from run_models import load_dataset, save_csv


mpl.rcParams.update({'font.family': 'Arial', 'svg.fonttype': 'none', 'pdf.fonttype': 42})


def encoded_shap(model, encoded, algorithm):
    if algorithm == 'XGBoost':
        matrix = xgboost.DMatrix(encoded, nthread=1)
        return model.get_booster().predict(matrix, pred_contribs=True).astype(float)
    explainer = shap.TreeExplainer(model)
    contributions = np.asarray(explainer.shap_values(encoded, check_additivity=False), dtype=float)
    base_value = float(np.asarray(explainer.expected_value).item())
    return np.column_stack([contributions, np.full(len(encoded), base_value)])


def calculate_oof_shap(workbook, results, dataset, categorical, numeric, output, algorithm):
    data, X, y, _ = load_dataset(workbook, f'{dataset} model', categorical, numeric)
    expected_n, expected_studies = (768, 21) if dataset == 'Lab' else (1543, 8)
    assert len(data) == expected_n and data.Reference.nunique() == expected_studies
    predicted = read_predictions(results, data)
    fold_settings = json.loads((results / 'LOSO_selection_and_tuning.json').read_text(encoding='utf-8'))
    assert len(fold_settings) == expected_studies
    values = pd.DataFrame(np.nan, index=X.index, columns=X.columns)
    bases = pd.Series(np.nan, index=X.index)
    checks = []

    for saved in fold_settings:
        fold, study = saved['fold'], saved['held_out_study']
        assert saved['selected_algorithm'] == algorithm
        test = data['Reference'].eq(study)
        train = ~test
        assert train.sum() == saved['n_train'] and test.sum() == saved['n_test']
        np.testing.assert_array_equal(test, predicted['fold'].eq(fold))
        assert values.loc[test].isna().all().all()
        selected = saved['search'][algorithm]['best_overrides']
        model = base_pipeline(algorithm, categorical, numeric).set_params(**selected)
        model.fit(X.loc[train], y.loc[train])
        observed_prediction = model.predict(X.loc[test])
        saved_prediction = predicted.loc[test, 'fixed_model'].to_numpy()
        np.testing.assert_allclose(observed_prediction, saved_prediction, atol=1e-6, rtol=1e-6)

        prep = model.named_steps['preprocess']
        phi = encoded_shap(model.named_steps['model'], prep.transform(X.loc[test]), algorithm)
        labels = [name for name, codes in zip(categorical, prep.named_transformers_['categorical'].categories_)
                  for _ in codes] + numeric
        assert phi.shape == (test.sum(), len(labels) + 1) and np.isfinite(phi).all()
        for name in X.columns:
            indices = np.flatnonzero(np.asarray(labels) == name)
            values.loc[test, name] = phi[:, indices].sum(axis=1)
        bases.loc[test] = phi[:, -1]
        reconstructed = values.loc[test].sum(axis=1) + bases.loc[test]
        np.testing.assert_allclose(reconstructed, saved_prediction, atol=5e-5, rtol=1e-5)
        checks.append({'dataset': dataset, 'algorithm': algorithm, 'fold': fold, 'held_out_study': study,
                       'n_test': int(test.sum()),
                       'max_prediction_difference': float(np.max(np.abs(observed_prediction - saved_prediction))),
                       'max_SHAP_additivity_error': float(np.max(np.abs(reconstructed - saved_prediction)))})

    assert values.notna().all().all() and bases.notna().all()
    by_study = values.abs().groupby(data['Reference']).mean()
    rank = by_study.rank(axis=1, ascending=False, method='min')
    importance_data = pd.DataFrame({'mean_abs_SHAP': by_study.mean(), 'observation_weighted_mean_abs_SHAP': values.abs().mean(),
                                    'studies_in_top_three': rank.le(3).sum(), 'median_study_rank': rank.median()})
    importance_data['label'] = [DISPLAY[name][0] for name in importance_data.index]
    importance_data['domain'] = [DISPLAY[name][1] for name in importance_data.index]
    importance_data = importance_data.sort_values('mean_abs_SHAP', ascending=False).rename_axis('feature')
    save_csv(importance_data.reset_index(), output, f'{dataset}_LOSO_SHAP_ranking.csv')
    save_csv(by_study.reset_index(), output, f'{dataset}_LOSO_SHAP_by_study.csv')
    save_csv(pd.DataFrame(checks), output, f'{dataset}_LOSO_SHAP_verification.csv')
    obs = predicted[['Excel_row', *IDENTIFIERS, TARGET, 'fold', 'fixed_model']].join(X)
    obs['SHAP_base_value'] = bases
    save_csv(obs.join(values.add_prefix('SHAP__')), output, f'{dataset}_LOSO_SHAP_points.csv')
    continuous_order = [name for name in importance_data.index if name in numeric]
    explanation = shap.Explanation(values=values[continuous_order].to_numpy(), data=X[continuous_order].to_numpy(),
                                   feature_names=[DISPLAY[name][0] for name in continuous_order])
    print(dataset, f'{len(data)} observations in {expected_studies} held-out studies', flush=True)
    print(importance_data[['label', 'mean_abs_SHAP', 'studies_in_top_three']].head().to_string(), flush=True)
    return predicted, (importance_data, explanation)


def plot_comparison(lab, field, output):
    fig = plt.figure(figsize=(7.2, 5.9))
    mean_max = max(summary.mean_abs_SHAP.max() for summary, _ in (lab, field))
    max_importance = np.ceil((mean_max + 0.015) * 10) / 10
    all_phi = np.concatenate([explanation.values.ravel() for _, explanation in (lab, field)])
    phi_limits = np.floor((all_phi.min() - 0.05) * 2) / 2, np.ceil((all_phi.max() + 0.05) * 2) / 2
    for offset, (summary, explanation), header in [(0.0, lab, 'Laboratory'), (0.5, field, 'Field')]:
        is_field = offset > 0
        ranking = fig.add_axes([0.205 + offset, 0.561, 0.267, 0.342])
        swarm = fig.add_axes([0.205 + offset, 0.080, 0.218, 0.342])
        importance(ranking, summary, max_importance, show_legend=is_field)
        numeric_beeswarm(fig, swarm, explanation, 0.434 + offset, order=np.arange(explanation.values.shape[1]),
                         bar_bottom=0.142, bar_height=0.199)
        swarm.set_xlim(phi_limits)
        fig.text(0.294 + offset, 0.958, header, ha='center', va='top', fontsize=9.6, fontweight='bold')
        tag(fig, '(b)' if is_field else '(a)', 0.015 + offset, 0.966)
        tag(fig, '(d)' if is_field else '(c)', 0.015 + offset, 0.455)
    stem = output / 'LOSO_SHAP_Lab_Field'
    fig.savefig(stem.with_suffix('.pdf'))
    fig.savefig(stem.with_suffix('.svg'))
    fig.savefig(stem.with_suffix('.png'), dpi=300)
    fig.savefig(stem.with_suffix('.tiff'), dpi=600, pil_kwargs={'compression': 'tiff_lzw'})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('workbook', type=Path)
    parser.add_argument('lab_results', type=Path)
    parser.add_argument('field_results', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--algorithm', choices=['XGBoost', 'Gradient Boosting'], default='Gradient Boosting')
    parser.add_argument('--main-figure', metavar='FILENAME')
    args = parser.parse_args()
    assert hashlib.sha256(args.workbook.read_bytes()).hexdigest() == FROZEN_HASH
    assert xgboost.__version__ == '2.1.4'
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    lab_predictions, lab = calculate_oof_shap(args.workbook, args.lab_results, 'Lab', LAB_CAT, LAB_NUM,
                                             out, args.algorithm)
    field_predictions, field = calculate_oof_shap(args.workbook, args.field_results, 'Field', FIELD_CAT, FIELD_NUM,
                                                 out, args.algorithm)
    if args.main_figure:
        fig = make_main_figure(lab_predictions, field_predictions, lab, field, oof_shap=True)
        save_figure(fig, out / args.main_figure)
    else:
        plot_comparison(lab, field, out)


if __name__ == '__main__':
    main()
