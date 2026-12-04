import argparse
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from plot_fig3_loso import read_predictions
from run_lab768_validation import FROZEN_HASH, LOSO_CANDIDATES
from run_models import IDENTIFIERS, LAB_CAT, LAB_NUM, TARGET, load_dataset, metrics, save_csv


mpl.rcParams.update({'font.family': 'Arial', 'font.size': 8.4, 'font.weight': 'bold', 'axes.labelweight': 'bold',
                     'axes.spines.right': False, 'axes.spines.top': False, 'axes.linewidth': 0.85,
                     'legend.frameon': False, 'svg.fonttype': 'none', 'pdf.fonttype': 42,
                     'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.bf': 'Arial:weight=bold'})
LABELS = ['Base', 'Base + molecular descriptors']
COUNTS = [7, 13]
COLORS = ['#2876A6', '#C7691A']


def validate_tuning(path, reference, folds):
    settings = json.loads((path / 'LOSO_selection_and_tuning.json').read_text(encoding='utf-8'))
    assert len(settings) == reference.nunique()
    for row in settings:
        assert row['selected_algorithm'] == 'Gradient Boosting'
        assert row['search']['Gradient Boosting']['candidate_count'] == LOSO_CANDIDATES
        test = folds.eq(row['fold'])
        assert reference.loc[test].eq(row['held_out_study']).all()
        assert test.sum() == row['n_test'] and (~test).sum() == row['n_train']


def compare_predictions(data, base_path, full_path, output):
    observed = data[TARGET]
    frames = [read_predictions(path, data) for path in (base_path, full_path)]
    columns = ['Excel_row', *IDENTIFIERS, TARGET, 'fold', 'training_mean']
    pd.testing.assert_frame_equal(frames[0][columns], frames[1][columns])
    reference = data['Reference']
    all_predictions = frames[0][columns].copy()
    summary, per_study = [], pd.DataFrame({'n': reference.value_counts(sort=False)})
    for (path, frame), label, count in zip(zip((base_path, full_path), frames), LABELS, COUNTS):
        validate_tuning(path, reference, frame['fold'])
        predictions = frame['fixed_model']
        all_predictions[label] = predictions
        study_mse = (observed - predictions).pow(2).groupby(reference).mean()
        per_study[f'{label} RMSE'] = np.sqrt(study_mse)
        summary.append({'Model': label, 'predictors': count, 'n': len(data), 'studies': reference.nunique(),
                        **metrics(observed, predictions), 'equal_study_RMSE': np.sqrt(study_mse.mean())})
    per_study['Full minus Base RMSE'] = per_study[f'{LABELS[1]} RMSE'] - per_study[f'{LABELS[0]} RMSE']
    scores = pd.DataFrame(summary)
    save_csv(scores, output, 'Fig_S5_LOSO_summary.csv')
    save_csv(all_predictions, output, 'Fig_S5_LOSO_predictions.csv')
    save_csv(per_study.rename_axis('Reference').reset_index(), output, 'Fig_S5_LOSO_by_study.csv')
    return scores, per_study


def draw(scores, output):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.52), gridspec_kw={'wspace': 0.29})
    labels = [r'Pooled LOSO $\mathbf{R}^{\mathbf{2}}$', 'Pooled LOSO RMSE']
    for i, (ax, metric, label) in enumerate(zip(axes, ('R2', 'RMSE'), labels)):
        values = scores[metric].to_numpy()
        change = float(values[1] - values[0])
        pad = max(abs(change) * 0.56, 0.018)
        ax.hlines(0, *sorted(values), color='#AEB9C2', linewidth=1.7, zorder=2)
        close = abs(change) / (abs(change) + 2 * pad) < 0.14
        for j, (value, color) in enumerate(zip(values, COLORS)):
            ax.scatter(value, 0, s=50, color=color, edgecolor='white', linewidth=0.65, zorder=3)
            above = not close or j == 0
            ax.annotate(f'{value:.3f}', (value, 0), xytext=(0, 9 if above else -8), textcoords='offset points',
                        ha='center', va='bottom' if above else 'top', color=color, fontsize=9.1)
        delta = f'Δ = {change:+.3f}'.replace('-', '−')
        ax.text(0.5, 0.14, delta, transform=ax.transAxes, ha='center', va='center', fontsize=8.5)
        ax.set(xlim=(values.min() - pad, values.max() + pad), ylim=(-0.70, 0.60), xlabel=label, yticks=[])
        ax.spines['left'].set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
        ax.grid(axis='x', linewidth=0.5, color='#DFE4E8')
        ax.set_axisbelow(True)
        ax.text(-0.14, 1.03, f'({chr(97 + i)})', transform=ax.transAxes, fontsize=11, va='bottom')
    handles = [Line2D([], [], marker='o', markersize=5.7, color=color, linestyle='',
                      label=f'{label} ({n} predictors)') for label, n, color in zip(LABELS, COUNTS, COLORS)]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.52, 0.96), ncols=2, fontsize=8.6)
    fig.subplots_adjust(left=0.093, right=0.97, bottom=0.24, top=0.75)
    stem = output / 'Fig_S5_GB_LOSO_molecular_descriptors'
    fig.savefig(stem.with_suffix('.pdf'))
    fig.savefig(stem.with_suffix('.svg'))
    fig.savefig(stem.with_suffix('.png'), dpi=300)
    fig.savefig(stem.with_suffix('.tiff'), dpi=600, pil_kwargs={'compression': 'tiff_lzw'})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('workbook', type=Path)
    parser.add_argument('base', type=Path)
    parser.add_argument('full', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    assert hashlib.sha256(args.workbook.read_bytes()).hexdigest() == FROZEN_HASH
    data, _, _, _ = load_dataset(args.workbook, 'Lab model', LAB_CAT, LAB_NUM)
    assert len(data) == 768 and data['Reference'].nunique() == 21
    scores, per_study = compare_predictions(data, args.base, args.full, args.output)
    draw(scores, args.output)
    print(scores.to_string(index=False), flush=True)
    print('Held-out studies with lower RMSE after adding descriptors:', (per_study['Full minus Base RMSE'] < 0).sum(),
          'out of', len(per_study), flush=True)


if __name__ == '__main__':
    main()
