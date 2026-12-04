from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd


OUTPUT = Path(__file__).resolve().parents[1] / 'results' / 'Figs_S6_S7_GB_LOSO'
SOURCE = OUTPUT.parent / 'Fig3_GB_LOSO'
TISSUE_NAMES = {0: 'Root', 1: 'Stem/shoot', 2: 'Leaf', 3: 'Fruit/seed'}
TISSUES = ['Root', 'Leaf', 'Stem/shoot', 'Fruit/seed']
ENVIRONMENT_EXPOSURE = ['Exposure Concentration', 'SOM', 'Soil pH', 'Growth Temperature', 'Growth Duration']
MOLECULAR = ['Chi3v', 'ALogP', 'SpMin8_Bhi', 'GATS3c', 'MinPartialCharge', 'TPSA']
FEATURES = ENVIRONMENT_EXPOSURE + MOLECULAR
LABELS = {
    'Exposure Concentration': 'PFAS concentration', 'Growth Temperature': 'Growth temperature',
    'Growth Duration': 'Growth duration', 'MinPartialCharge': 'Min partial charge',
}
FEATURE_CMAP = LinearSegmentedColormap.from_list('feature_value', ['#397AB7', '#DFE1E8', '#BE436B'])
IMPORTANCE_CMAP = LinearSegmentedColormap.from_list('mean_absolute_shap', ['#F6FAF9', '#C8E0DA', '#70AEA2', '#176C60'])

mpl.rcParams.update({
    'font.family': 'Arial', 'font.size': 9, 'font.weight': 'bold', 'axes.labelsize': 9.5,
    'axes.labelweight': 'bold', 'axes.titleweight': 'bold', 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.linewidth': 0.8, 'pdf.fonttype': 42, 'svg.fonttype': 'none',
})


def read_lab_shap():
    data = pd.read_csv(SOURCE / 'Lab_LOSO_SHAP_points.csv', dtype={'Reference': str})
    values = data[FEATURES]
    all_shap = data.filter(regex=r'^SHAP__')
    shap = all_shap.rename(columns=lambda name: name.removeprefix('SHAP__'))[FEATURES]
    assert data['Excel_row'].is_unique
    assert np.isfinite(values.to_numpy()).all() and np.isfinite(all_shap.to_numpy()).all()
    assert len(data) == 768 and data['Reference'].nunique() == 21
    assert data.groupby('Reference')['fold'].nunique().eq(1).all()
    assert data.groupby('fold')['Reference'].nunique().eq(1).all()
    np.testing.assert_allclose(all_shap.sum(axis=1) + data['SHAP_base_value'],
                               data['fixed_model'], rtol=0, atol=1e-10)
    tissue = data['Plant tissue group classify'].map(TISSUE_NAMES)
    assert set(tissue.unique()) == set(TISSUES)
    return data, values, shap, tissue


def save_figure(fig, name):
    stem = OUTPUT / name
    fig.savefig(stem.with_suffix('.pdf'), dpi=600)
    fig.savefig(stem.with_suffix('.svg'), dpi=600)
    fig.savefig(stem.with_suffix('.png'), dpi=300)
    fig.savefig(stem.with_suffix('.tiff'), dpi=600, pil_kwargs={'compression': 'tiff_lzw'})
    plt.close(fig)


def plot_importance(means, counts, study_counts):
    matrix = means.T.to_numpy()
    maximum = np.ceil(matrix.max() * 5) / 5
    fig, ax = plt.subplots(figsize=(7.1, 4.35))
    fig.subplots_adjust(left=0.27, right=0.855, top=0.874, bottom=0.065)
    heatmap = ax.imshow(matrix, cmap=IMPORTANCE_CMAP, vmin=0, vmax=maximum, aspect='auto')
    for (row, col), value in np.ndenumerate(matrix):
        ax.text(col, row, f'{value:.3f}', ha='center', va='center', fontsize=9,
                color='white' if value > 0.72 * maximum else '#10362E')
    ax.set_yticks(np.arange(len(FEATURES)), [LABELS.get(feature, feature) for feature in FEATURES])
    headers = [f'{name}\n(n = {counts[name]}, k = {study_counts[name]})' for name in TISSUES]
    ax.set_xticks(np.arange(len(TISSUES)), headers)
    ax.xaxis.tick_top()
    ax.tick_params(axis='both', which='both', length=0, pad=6)
    ax.set_xticks(np.arange(-0.5, len(TISSUES), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(FEATURES), 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=1.1)
    ax.axhline(len(ENVIRONMENT_EXPOSURE) - 0.5, color='#7B918B', linewidth=1.0)
    ax.spines[['left', 'bottom']].set_visible(False)
    cax = fig.add_axes([0.877, 0.178, 0.016, 0.584])
    colorbar = fig.colorbar(heatmap, cax=cax, ticks=np.linspace(0, maximum, round(maximum / 0.2) + 1))
    colorbar.set_label('Mean absolute SHAP value', labelpad=7)
    colorbar.outline.set_visible(False)
    save_figure(fig, 'Fig_S6_Lab_GB_LOSO_tissue_importance')


def swarm_offsets(values, lower, upper):
    bins = np.floor((values - lower) / (upper - lower) * 85).astype(int)
    offsets = np.zeros(len(values))
    for point_bin in np.unique(bins):
        indices = np.flatnonzero(bins == point_bin)
        sequence = np.arange(len(indices))
        levels = np.ceil(sequence / 2) * np.where(sequence % 2, 1, -1)
        offsets[indices] = levels * min(0.075, 0.32 / max(1, np.max(np.abs(levels))))
    return offsets


def plot_distributions(values, shap, tissue, counts, study_counts):
    limits = values.quantile([0.05, 0.95])
    span = limits.iloc[1] - limits.iloc[0]
    assert span.gt(0).all()
    colors = ((values - limits.iloc[0]) / span).clip(0, 1)
    lower = np.floor((shap.to_numpy().min() - 0.08) * 5) / 5
    upper = np.ceil((shap.to_numpy().max() + 0.08) * 5) / 5
    n_features = len(FEATURES)
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 6.25), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.237, right=0.866, top=0.925, bottom=0.096, wspace=0.145, hspace=0.28)
    for index, (ax, name) in enumerate(zip(axes.flat, TISSUES)):
        mask = tissue.eq(name)
        ax.axvline(0, color='#8E989E', linewidth=0.8, zorder=1)
        for row, feature in enumerate(FEATURES[::-1]):
            contributions = shap.loc[mask, feature].to_numpy()
            ax.axhline(row, color='#E9EDF0', linewidth=0.6, zorder=0)
            ax.scatter(contributions, row + swarm_offsets(contributions, lower, upper),
                       c=colors.loc[mask, feature], cmap=FEATURE_CMAP, vmin=0, vmax=1,
                       s=6, linewidths=0, alpha=0.82, zorder=2, rasterized=True)
        ax.axhline(len(MOLECULAR) - 0.5, color='#AEB9BF', linewidth=0.75, linestyle='--')
        ax.set_title(f'({chr(97 + index)}) {name} (n = {counts[name]}, k = {study_counts[name]})',
                     loc='left', fontsize=9.5, pad=6)
        ax.set_yticks(np.arange(n_features), [LABELS.get(feature, feature) for feature in FEATURES[::-1]])
        ax.xaxis.set_major_locator(MultipleLocator(0.5))
        ax.set(xlim=(lower, upper), ylim=(-0.55, n_features - 0.45))
        ax.tick_params(axis='y', length=0, pad=5, labelsize=8.4, labelleft=index % 2 == 0)
        ax.spines['left'].set_visible(False)
        if index >= 2:
            ax.set_xlabel('SHAP value')
    cax = fig.add_axes([0.895, 0.383, 0.015, 0.27])
    colorbar = fig.colorbar(mpl.cm.ScalarMappable(norm=Normalize(0, 1), cmap=FEATURE_CMAP), cax=cax)
    colorbar.set_ticks([0, 1], labels=['Low', 'High'])
    colorbar.ax.tick_params(length=0, pad=3, labelsize=8)
    colorbar.set_label('Feature value', labelpad=7)
    colorbar.outline.set_visible(False)
    save_figure(fig, 'Fig_S7_Lab_GB_LOSO_tissue_distributions')


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    data, values, shap, tissue = read_lab_shap()
    counts = tissue.value_counts().reindex(TISSUES)
    study_counts = data['Reference'].groupby(tissue).nunique().reindex(TISSUES)
    within_study = shap.abs().groupby([tissue, data['Reference']]).mean()
    means = within_study.groupby(level=0).mean().reindex(TISSUES)
    audited = pd.read_csv(OUTPUT.parent / 'Pre_results_audit' / 'Lab_tissue_GB_LOSO_SHAP.csv')
    np.testing.assert_allclose(means, audited.pivot(index='tissue_group', columns='predictor',
                                                 values='mean_abs_SHAP').loc[TISSUES, FEATURES], atol=1e-12)
    plot_importance(means, counts, study_counts)
    plot_distributions(values, shap, tissue, counts, study_counts)
    print(pd.DataFrame({'n': counts, 'k': study_counts}).to_string())
    print(means.T.round(3).to_string())


if __name__ == '__main__':
    main()
