import argparse
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, MultipleLocator
from joblib import load
import numpy as np
import pandas as pd
import shap

from plot_lab768 import save_figure
from plot_revision_figures import BASELINE, DISPLAY, FEATURE_CMAP, FIELD_STYLES, FIT, LAB_BLUE
from plot_revision_figures import bold_axes, calibration, importance, tag
from run_models import FIELD_CAT, FIELD_NUM, IDENTIFIERS, LAB_CAT, LAB_NUM, SEED, TARGET
from run_models import load_dataset, metrics


mpl.rcParams.update({'font.family': 'Arial', 'svg.fonttype': 'none', 'pdf.fonttype': 42})


def read_predictions(path, data):
    frame = pd.read_csv(path / 'LOSO_predictions.csv', dtype={'Reference': str})
    pd.testing.assert_frame_equal(frame[['Excel_row', *IDENTIFIERS]], data[['Excel_row', *IDENTIFIERS]])
    np.testing.assert_allclose(frame[TARGET], data[TARGET], atol=1e-12)
    assert frame.groupby('fold')['Reference'].nunique().eq(1).all()
    assert frame.groupby('Reference')['fold'].nunique().eq(1).all()
    assert np.isfinite(frame['fixed_model']).all()
    summary = pd.read_csv(path / 'LOSO_summary.csv')
    expected = summary.loc[summary['analysis'].eq('Fixed screening winner')].iloc[0]
    for key, score in metrics(frame[TARGET], frame['fixed_model']).items():
        np.testing.assert_allclose(score, expected[key], atol=1e-12)
    return frame


def observed_vs_predicted(ax, frame, is_field):
    column = 'fixed_model'
    all_values = frame[[TARGET, column]].to_numpy()
    limits = np.floor(2 * (all_values.min() - 0.12)) / 2, np.ceil(2 * (all_values.max() + 0.12)) / 2
    if is_field:
        assert set(frame.Reference) == FIELD_STYLES.keys()
        for study, (color, marker) in FIELD_STYLES.items():
            study_rows = frame.loc[frame.Reference.eq(study)]
            ax.scatter(study_rows[TARGET], study_rows[column], s=8.4, c=color, marker=marker,
                       alpha=0.47, linewidths=0, zorder=2)
    else:
        ax.scatter(frame[TARGET], frame[column], s=8.5, color=LAB_BLUE, alpha=0.44, linewidths=0, zorder=2)

    support = np.linspace(frame[TARGET].min(), frame[TARGET].max(), 200)
    fit, lower, upper = calibration(frame, column, support)
    ax.fill_between(support, lower, upper, color=FIT, alpha=0.13, linewidth=0, zorder=1)
    ax.plot(limits, limits, linestyle=(0, (4, 2)), color=BASELINE, linewidth=1.15, zorder=3, label='1:1 line')
    ax.plot(support, fit, color=FIT, linewidth=1.4, zorder=4, label='Calibration fit')
    ax.set(xlim=limits, ylim=limits, aspect='equal',
           xlabel=r'Observed log$_{\mathbf{10}}$ PFAS concentration',
           ylabel=r'Predicted log$_{\mathbf{10}}$ PFAS concentration')
    interval = 1 if is_field else 2
    ax.xaxis.set_major_locator(MultipleLocator(interval))
    ax.yaxis.set_major_locator(MultipleLocator(interval))
    scores = metrics(frame[TARGET], frame[column])
    r_squared = r'$\mathbf{R}^{\mathbf{2}}$'
    stats = f'{r_squared} = {scores["R2"]:.3f}\nRMSE = {scores["RMSE"]:.3f}\nn = {len(frame)}'.replace('-', '−')
    ax.text(0.052, 0.96, stats, transform=ax.transAxes, va='top', ha='left', fontweight='bold', fontsize=8.2)
    ax.legend(loc='lower right', handlelength=1.55, handletextpad=0.34, labelspacing=0.21,
              borderaxespad=0.32, prop={'size': 7.9, 'weight': 'bold'})
    bold_axes(ax)


def legend_of_studies(fig):
    handles = [Line2D([], [], marker=marker, lw=0, markersize=3.6, markeredgewidth=0, color=color,
                      label=study.replace(' et al., ', ' (') + ')')
               for study, (color, marker) in FIELD_STYLES.items()]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.778, 0.974), ncol=4,
               handlelength=0.66, columnspacing=0.47, handletextpad=0.25, labelspacing=0.18,
               borderaxespad=0.0, fontsize=6.8)


def numeric_beeswarm(fig, ax, explanation, xbar, order=None, bar_bottom=0.108, bar_height=0.140):
    np.random.seed(SEED)
    options = {} if order is None else {'order': order}
    shap.plots.beeswarm(explanation, ax=ax, max_display=explanation.values.shape[1], color=FEATURE_CMAP,
                        alpha=0.66, s=6.1, plot_size=None, show=False, color_bar=False, **options)
    ax.set(ylabel='', xlabel='SHAP value')
    ax.tick_params(axis='y', labelsize=8.1, length=0, pad=2.9)
    ax.tick_params(axis='x', labelsize=8.1)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    ax.xaxis.label.set_fontsize(9.0)
    ax.spines['left'].set_visible(True)
    bold_axes(ax)
    for tick in ax.get_yticklabels():
        tick.set_color('black')
    cax = fig.add_axes([xbar, bar_bottom, 0.0075, bar_height])
    colorbar = fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0, 1), cmap=FEATURE_CMAP), cax=cax)
    colorbar.set_ticks([0, 1], labels=['Low', 'High'])
    colorbar.ax.tick_params(length=0, pad=2.1, labelsize=7.7)
    for tick in colorbar.ax.get_yticklabels():
        tick.set_fontweight('bold')
    colorbar.outline.set_linewidth(0.55)
    fig.text(xbar + 0.050, bar_bottom + bar_height / 2, 'Feature value', rotation=270, rotation_mode='anchor',
             ha='center', va='center', fontweight='bold', fontsize=7.8)


def make_main_figure(lab, field, lab_shap, field_shap, oof_shap=False):
    fig = plt.figure(figsize=(7.2, 8.50))
    maximum = max(order.mean_abs_SHAP.max() for order, _ in (lab_shap, field_shap))
    shared_shap_limit = np.ceil((maximum + 0.01) * 10) / 10
    if oof_shap:
        signed = np.concatenate([explanation.values.ravel() for _, explanation in (lab_shap, field_shap)])
        swarm_limits = np.floor((signed.min() - 0.05) * 2) / 2, np.ceil((signed.max() + 0.05) * 2) / 2
    for offset, frame, (order, explanation) in [(0.0, lab, lab_shap), (0.5, field, field_shap)]:
        is_field = offset > 0
        a = fig.add_axes([0.137 + offset, 0.687, 0.330, 0.242])
        c = fig.add_axes([0.204 + offset, 0.368, 0.269, 0.228])
        e = fig.add_axes([0.204 + offset, 0.064, 0.217, 0.233])
        observed_vs_predicted(a, frame, is_field)
        importance(c, order, shared_shap_limit, show_legend=is_field)
        swarm_order = np.arange(explanation.values.shape[1]) if oof_shap else None
        numeric_beeswarm(fig, e, explanation, 0.434 + offset, order=swarm_order)
        if oof_shap:
            e.set_xlim(swarm_limits)
        labels = ('(b)', '(d)', '(f)') if is_field else ('(a)', '(c)', '(e)')
        for label, ypos in zip(labels, (0.975, 0.622, 0.307)):
            tag(fig, label, 0.014 + offset, ypos)
    legend_of_studies(fig)
    return fig
