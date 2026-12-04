import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, MultipleLocator
import numpy as np
import pandas as pd
import shap

from run_models import FIELD_CAT, LAB_CAT, SEED, TARGET, metrics


mpl.rcParams.update({
    'font.family': 'Arial', 'font.size': 8.4, 'axes.labelsize': 9.2, 'axes.labelweight': 'bold',
    'xtick.labelsize': 8.4, 'ytick.labelsize': 8.4, 'axes.spines.right': False,
    'axes.spines.top': False, 'axes.linewidth': 0.8, 'xtick.major.width': 0.7, 'ytick.major.width': 0.7,
    'xtick.major.size': 3.0, 'ytick.major.size': 3.0, 'legend.frameon': False, 'legend.fontsize': 8.2,
    'pdf.fonttype': 42, 'svg.fonttype': 'none', 'savefig.facecolor': 'white',
    'axes.unicode_minus': True, 'mathtext.fontset': 'custom',
    'mathtext.rm': 'Arial', 'mathtext.bf': 'Arial:weight=bold',
})

DATASETS = ('Lab', 'Field')
LIMITS = {'Lab': (-3, 6), 'Field': (-2.3, 3.65)}
LAB_BLUE, FIT, BASELINE = '#2776A8', '#D66015', '#7C828A'
FIELD_STYLES = {
    'Battisti et al., 2024': ('#8B63AD', 'D'), 'Battisti et al., 2025': ('#D85681', 'v'),
    'Che et al., 2024': ('#5476B4', 's'), 'Liu et al., 2019': ('#479BCA', 'o'),
    'Liu et al., 2022': ('#DF9757', '^'), 'Streets et al., 2026': ('#6E644B', 'P'),
    'Wen et al., 2014': ('#5BA66F', 'o'), 'Zhang et al., 2020': ('#A28035', 'h'),
}
DOMAINS = {'Plant': '#288557', 'Environment': '#287EAA', 'Exposure': '#7A4B99', 'Molecular': '#CA5A16'}
DISPLAY = {
    'Plant tissue group classify': ('Tissue group', 'Plant'), 'Plant tissue group': ('Tissue group', 'Plant'),
    'Morphotypes': ('Morphotype', 'Plant'), 'Morphotype': ('Morphotype', 'Plant'),
    'Exposure Concentration': ('PFAS concentration', 'Exposure'),
    'Measured soil concentration of the corresponding PFAS': ('PFAS concentration', 'Exposure'),
    'Soil pH': ('Soil pH', 'Environment'), 'SOM': ('SOM', 'Environment'),
    'Growth Duration': ('Growth duration', 'Exposure'), 'Growth Temperature': ('Growth temperature', 'Exposure'),
    'Chi3v': ('Chi3v', 'Molecular'), 'MinPartialCharge': ('Min partial charge', 'Molecular'),
    'TPSA': ('TPSA', 'Molecular'), 'ALogP': ('ALogP', 'Molecular'), 'GATS3c': ('GATS3c', 'Molecular'),
    'SpMin8_Bhi': ('SpMin8_Bhi', 'Molecular'),
}
FEATURE_CMAP = mpl.colors.LinearSegmentedColormap.from_list('feature_value', ['#294EAA', '#E2E6ED', '#B52742'])
GROUPED_COLUMN = 'LightGBM · expanded search'


def calibration(data, column, grid):
    x, y = data[TARGET].to_numpy(), data[column].to_numpy()
    slope, intercept = np.polyfit(x, y, 1)
    # Resample whole studies, preserving the within-study clustering of OOF observations.
    moments = []
    for _, rows in data.groupby('Reference', sort=True):
        a, b = rows[TARGET].to_numpy(), rows[column].to_numpy()
        moments.append([len(a), a.sum(), b.sum(), a @ a, a @ b])
    sufficient = np.asarray(moments)
    rng = np.random.default_rng(SEED)
    clusters = rng.integers(0, len(sufficient), size=(1500, len(sufficient)))
    n, sx, sy, sxx, sxy = sufficient[clusters].sum(axis=1).T
    denom = n * sxx - sx ** 2
    if not np.all(denom > 0):
        raise ValueError('At least one resampled calibration is singular')
    slopes = (n * sxy - sx * sy) / denom
    intercepts = (sy - slopes * sx) / n
    lower, upper = np.quantile(intercepts[:, None] + slopes[:, None] * grid, [0.025, 0.975], axis=0)
    return intercept + slope * grid, lower, upper


def bold_axes(ax):
    for spine in ('left', 'bottom'):
        ax.spines[spine].set_linewidth(1.15)
    ax.tick_params(axis='both', width=1.0)
    for label in [ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels()]:
        label.set_fontweight('bold')


def importance(ax, frame, max_range, show_legend):
    y = np.arange(len(frame))
    colors = [DOMAINS[d] for d in frame.domain]
    ax.hlines(y, 0, frame.mean_abs_SHAP, color=colors, alpha=0.35, linewidth=0.8)
    ax.scatter(frame.mean_abs_SHAP, y, c=colors, s=31, linewidths=0, zorder=3)
    ax.set_yticks(y, labels=frame.label.tolist())
    ax.set_ylim(len(frame) - 0.5, -0.5)
    ax.set_xlim(0, max_range)
    ax.set_xlabel('Mean absolute SHAP value')
    ax.xaxis.set_major_locator(MaxNLocator(6, steps=[1, 2, 2.5, 5, 10]))
    ax.grid(axis='x', color='#DDE1E6', linewidth=0.55, linestyle='--')
    ax.set_axisbelow(True)
    ax.tick_params(axis='y', length=2.4, pad=2.6)
    bold_axes(ax)
    if show_legend:
        ax.legend(handles=[Line2D([], [], marker='o', lw=0, markersize=4.4, markeredgewidth=0, color=color,
                                  label=name) for name, color in DOMAINS.items()],
                  loc='lower right', handlelength=0.62, handletextpad=0.38, labelspacing=0.23, borderaxespad=0.3,
                  prop={'size': 8.2, 'weight': 'bold'})


def tag(fig, text, x, y):
    fig.text(x, y, text, fontsize=13.0, fontweight='bold', ha='left', va='top')
