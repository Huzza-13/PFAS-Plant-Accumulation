from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


OUTPUT = Path(__file__).resolve().parents[1] / 'results' / 'FigS8_GB_LOSO'
SOURCE = OUTPUT.parent / 'Fig3_GB_LOSO'
CHEMISTRY = OUTPUT.parent / 'FigS4_descriptor_screening' / 'Fig_S4_compounds.csv'
NAME = 'PFASs Name'
CARBON = 'Carbon number'
CLASS = 'PFAS class'
FEATURES = ['Chi3v', 'ALogP', 'SpMin8_Bhi', 'GATS3c', 'MinPartialCharge', 'TPSA']
LABELS = {'MinPartialCharge': 'Min partial charge'}
DATASETS = {'Lab': 'Laboratory model', 'Field': 'Field model'}
EXPECTED_COUNTS = {'Lab': (768, 21, 21), 'Field': (1543, 8, 16)}
# Use the same carbon-number convention and functional classes as Fig. S4.
# PFDoA is the name used for perfluorododecanoic acid in the field workbook.
FIELD_ONLY = {
    'PFUnDA': (11, 'PFCA'), 'PFDoA': (12, 'PFCA'), 'PFTeDA': (14, 'PFCA'),
    '6:2 Cl-PFESA': (8, 'Ether-PFAS'),
}
CLASS_STYLES = {
    'PFCA': ('#386E8E', 'o', '-'),
    'PFSA': ('#548574', 's', '--'),
    'PAP': ('#AF741F', '^', 'none'),
    'Ether-PFAS': ('#786998', 'D', 'none'),
    'FOSA/FOSAA': ('#AB5E72', 'P', 'none'),
    'FTSA': ('#BB4F1A', 'v', 'none'),
}

mpl.rcParams.update({
    'font.family': 'Arial', 'font.size': 8.5, 'font.weight': 'bold',
    'axes.labelsize': 9.5, 'axes.labelweight': 'bold', 'axes.titleweight': 'bold',
    'axes.spines.right': False, 'axes.spines.top': False, 'axes.linewidth': 0.8,
    'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'pdf.fonttype': 42, 'svg.fonttype': 'none', 'legend.frameon': False,
})


def load_chemistry():
    lab = pd.read_csv(CHEMISTRY).set_index(NAME)
    lab = lab[['Carbon Chain Length', 'PFAS class label']].set_axis([CARBON, CLASS], axis=1)
    field = pd.DataFrame.from_dict(FIELD_ONLY, orient='index', columns=[CARBON, CLASS])
    chemistry = pd.concat([lab, field]).rename_axis(NAME)
    assert chemistry.index.is_unique and set(chemistry[CLASS]) == set(CLASS_STYLES)
    assert np.equal(chemistry[CARBON], chemistry[CARBON].astype(int)).all()
    chemistry[CARBON] = chemistry[CARBON].astype(int)
    return chemistry


def get_shap(dataset, chemistry):
    data = pd.read_csv(SOURCE / f'{dataset}_LOSO_SHAP_points.csv', dtype={'Reference': str})
    assert data['Excel_row'].is_unique
    assert (len(data), data['Reference'].nunique(), data[NAME].nunique()) == EXPECTED_COUNTS[dataset]
    assert data.groupby('Reference')['fold'].nunique().eq(1).all()
    assert data.groupby('fold')['Reference'].nunique().eq(1).all()
    all_shap = data.filter(regex=r'^SHAP__')
    shap = all_shap.rename(columns=lambda col: col.removeprefix('SHAP__'))[FEATURES]
    assert np.isfinite(all_shap.to_numpy()).all() and np.isfinite(data[FEATURES].to_numpy()).all()
    np.testing.assert_allclose(all_shap.sum(axis=1) + data['SHAP_base_value'],
                               data['fixed_model'], rtol=0, atol=1e-10)
    saved_importance = pd.read_csv(SOURCE / f'{dataset}_LOSO_SHAP_ranking.csv').set_index('feature')
    importance = shap.abs().groupby(data['Reference']).mean().mean().rename('Mean absolute SHAP')
    np.testing.assert_allclose(importance, saved_importance.loc[FEATURES, 'mean_abs_SHAP'], atol=1e-10)
    assert data.groupby(NAME)[FEATURES].nunique().eq(1).all().all()
    descriptors = data.drop_duplicates(NAME).set_index(NAME)[FEATURES]

    metadata = data.groupby(NAME).agg(Observations=('Excel_row', 'size'), Studies=('Reference', 'nunique'))
    metadata = metadata.join(chemistry, how='left', validate='1:1')
    assert metadata[[CARBON, CLASS]].notna().all().all(), metadata.loc[metadata[CARBON].isna()]
    distributions = shap.groupby(data[NAME]).quantile([0.25, 0.50, 0.75])
    distributions = distributions.rename_axis([NAME, 'Quantile']).stack().rename('SHAP')
    distributions = distributions.rename_axis([NAME, 'Quantile', 'Descriptor']).reset_index()
    distributions = distributions.pivot(index=[NAME, 'Descriptor'], columns='Quantile', values='SHAP')
    distributions = distributions.rename(columns={0.25: 'Q1', 0.50: 'Median', 0.75: 'Q3'}).reset_index()
    distributions = distributions.join(metadata, on=NAME, validate='m:1')
    assert len(distributions) == len(metadata) * len(FEATURES)
    assert metadata['Observations'].sum() == len(shap)
    assert distributions[['Q1', 'Median', 'Q3']].notna().all().all()
    assert distributions['Q1'].le(distributions['Median']).all()
    assert distributions['Median'].le(distributions['Q3']).all()
    distributions.insert(0, 'Dataset', dataset)
    return distributions, importance, descriptors.join(chemistry, validate='1:1'), len(data)


def plot_panel(ax, compound_data, feature, importance, limits, letter, bottom_row):
    frame = compound_data.loc[compound_data.Descriptor.eq(feature)].sort_values(CARBON)
    ax.axhline(0, color='#90989D', linestyle='--', linewidth=0.8, zorder=1)
    for label, (color, marker, line) in CLASS_STYLES.items():
        group = frame.loc[frame[CLASS].eq(label)]
        ax.errorbar(group[CARBON], group['Median'],
                    yerr=[group['Median'] - group['Q1'], group['Q3'] - group['Median']],
                    fmt=marker, linestyle=line, color=color, markersize=4.8,
                    markeredgecolor='white', markeredgewidth=0.55,
                    elinewidth=0.7, capsize=1.6, linewidth=0.9, zorder=2)
    ax.set_title(f'{LABELS.get(feature, feature)}\nMean |SHAP| = {importance[feature]:#.3g}',
                 fontsize=8.5, pad=4)
    ax.text(-0.03, 1.035, f'({letter})', transform=ax.transAxes,
            ha='left', va='bottom', fontsize=9.5)
    ax.set(xlim=(2.35, 20.75), ylim=limits, xticks=[4, 8, 12, 16, 20])
    ax.tick_params(axis='x', labelbottom=bottom_row, length=3)
    ax.tick_params(axis='y', length=3)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))


def draw_figure(compounds, importance, sizes):
    combined = pd.concat(compounds.values(), ignore_index=True)
    bounds = combined.groupby('Descriptor').agg(lower=('Q1', 'min'), upper=('Q3', 'max'))
    bounds['lower'] = bounds['lower'].clip(upper=0)
    bounds['upper'] = bounds['upper'].clip(lower=0)
    spacing = 0.075 * (bounds['upper'] - bounds['lower'])
    bounds['lower'] -= spacing
    bounds['upper'] += spacing

    fig = plt.figure(figsize=(7.1, 8.25))
    blocks = [(0.927, 0.57, 0.975), (0.461, 0.104, 0.509)]
    for index, ((dataset, label), (top, bottom, header)) in enumerate(zip(DATASETS.items(), blocks)):
        count = compounds[dataset][NAME].nunique()
        fig.text(0.50, header, f'{label} ({count} PFASs, {sizes[dataset]} observations)',
                 fontsize=10.5, ha='center', va='center')
        grid = fig.add_gridspec(2, 3, left=0.109, right=0.987, top=top, bottom=bottom,
                               wspace=0.40, hspace=0.42)
        ranked_features = importance[dataset].sort_values(ascending=False, kind='stable').index
        for j, feature in enumerate(ranked_features):
            ax = fig.add_subplot(grid[j // 3, j % 3])
            plot_panel(ax, compounds[dataset], feature, importance[dataset],
                       tuple(bounds.loc[feature]), chr(97 + index * len(FEATURES) + j), j >= 3)

    fig.text(0.022, 0.52, 'SHAP value', rotation=90, rotation_mode='anchor',
             va='center', ha='center', fontsize=9.5)
    fig.supxlabel('Carbon number', y=0.055, fontsize=9.5, weight='bold')
    handles = [Line2D([], [], color=color, marker=marker, linestyle=line, markersize=5,
                      markeredgecolor='white', markeredgewidth=0.5, linewidth=1.0, label=label)
               for label, (color, marker, line) in CLASS_STYLES.items()]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.51, 0.008), ncols=6,
               fontsize=8, columnspacing=1.25, handletextpad=0.45, handlelength=1.8)
    stem = OUTPUT / 'Fig_S8_GB_LOSO_Lab_Field_molecular_SHAP'
    fig.savefig(stem.with_suffix('.pdf'), dpi=600)
    fig.savefig(stem.with_suffix('.svg'), dpi=600)
    fig.savefig(stem.with_suffix('.png'), dpi=300)
    fig.savefig(stem.with_suffix('.tiff'), dpi=600, pil_kwargs={'compression': 'tiff_lzw'})
    plt.close(fig)
    return combined


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    compounds, importance, descriptors, sizes = {}, {}, {}, {}
    chemistry = load_chemistry()
    correlations = []
    for dataset in DATASETS:
        compounds[dataset], importance[dataset], descriptors[dataset], sizes[dataset] = get_shap(
            dataset, chemistry,
        )
        corr = descriptors[dataset][[CARBON, 'ALogP', 'Chi3v']].corr()
        correlations.append({'Dataset': dataset, 'Compounds': len(descriptors[dataset]),
                             'ALogP_vs_Chi3v': corr.loc['ALogP', 'Chi3v'],
                             'ALogP_vs_carbon_number': corr.loc['ALogP', CARBON],
                             'Chi3v_vs_carbon_number': corr.loc['Chi3v', CARBON]})
        print(dataset, sizes[dataset], 'observations')
        print(descriptors[dataset][CLASS].value_counts().to_string())
        print(importance[dataset].sort_values(ascending=False).round(3).to_string())
    shared = descriptors['Lab'].index.intersection(descriptors['Field'].index)
    assert len(shared) == 12
    np.testing.assert_allclose(descriptors['Lab'].loc[shared, FEATURES],
                               descriptors['Field'].loc[shared, FEATURES], atol=1e-7, rtol=1e-6)
    combined = draw_figure(compounds, importance, sizes)
    combined.to_csv(OUTPUT / 'S8_compound_SHAP_summary.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(importance).rename_axis('Descriptor').to_csv(
        OUTPUT / 'S8_descriptor_global_importance.csv', encoding='utf-8-sig')
    correlations = pd.DataFrame(correlations)
    correlations.to_csv(OUTPUT / 'S8_compound_descriptor_correlations.csv', index=False, encoding='utf-8-sig')
    print(correlations.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
