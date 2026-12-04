import argparse
from itertools import combinations
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, to_rgba
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd


CHAIN = 'Carbon Chain Length'
NAME = 'PFASs Name'
CLASS = 'PFAS class'
DESCRIPTORS = ['Chi3v', 'MinPartialCharge', 'MolWt', 'NumRotatableBonds', 'PEOE_VSA4', 'TPSA',
               'NumF', 'ALogP', 'ATS3s', 'GATS3c', 'SpMin8_Bhi']
KEEP = ['Chi3v', 'MinPartialCharge', 'TPSA', 'ALogP', 'GATS3c', 'SpMin8_Bhi']
OMIT = [v for v in DESCRIPTORS if v not in KEEP]
THRESHOLD = 0.90
RETAINED_COLOR = '#205773'
EXCLUDED_COLOR = '#5F646A'
COLORS = ['#3D6F8E', '#5F8F82', '#B47A39', '#8174A2', '#A3596B', '#4C7264']
CLASSES = {
    'PFCA': ['PFBA', 'PFPeA', 'PFHxA', 'PFHpA', 'PFOA', 'PFNA', 'PFDA'],
    'PFSA': ['PFBS', 'PFHxS', 'PFOS'], 'PAP': ['8:2 diPAP'],
    'Ether-PFAS': ['PFMOAA', 'GenX'], 'FOSA/FOSAA': ['FBSA', 'FHxSA', 'FOSA', 'N-EtFOSA', 'N-EtFOSAA'],
    'FTSA': ['4:2 FTSA', '6:2 FTSA', '8:2 FTSA'],
}
# Align nontraditional compounds with the original figure script's total-carbon convention.
CARBON = {'8:2 diPAP': 20, 'PFMOAA': 3, '4:2 FTSA': 6, '6:2 FTSA': 8, '8:2 FTSA': 10}

mpl.rcParams.update({'font.family': 'Arial', 'font.size': 8, 'pdf.fonttype': 42, 'svg.fonttype': 'none',
                     'axes.unicode_minus': True, 'savefig.facecolor': 'white'})


def unique_compounds(table, include_metadata=True):
    nonempty = table.notna().any(axis=1)
    print(f'{len(table)} workbook rows, {nonempty.sum()} nonempty observations')
    table = table.loc[nonempty].copy()
    metadata = [CLASS, CHAIN] if include_metadata else []
    columns = [NAME, *metadata, *DESCRIPTORS]
    reduced = table[columns].drop_duplicates()
    if reduced[NAME].duplicated().any() or reduced.isna().any().any():
        raise ValueError('Compound descriptors or classes are inconsistent or incomplete')
    return reduced.set_index(NAME)


def correlations(table, workbook_label):
    corr = table[DESCRIPTORS].corr()
    pairs = [dict(dataset=workbook_label, descriptor_1=a, descriptor_2=b, r=float(corr.loc[a, b]))
             for a, b in combinations(DESCRIPTORS, 2)]
    decisions = []
    for a in DESCRIPTORS:
        comparators = [b for b in KEEP if b != a]
        b = corr.loc[a, comparators].abs().idxmax()
        decisions.append(dict(dataset=workbook_label, descriptor=a, decision='Retained' if a in KEEP else 'Excluded',
                              closest_retained=b, r=float(corr.loc[a,b]), abs_r=float(abs(corr.loc[a,b]))))
    return pd.DataFrame(pairs), pd.DataFrame(decisions)


def draw_heatmap(fig, matrix):
    ax = fig.add_axes([0.164, 0.255, 0.404, 0.532])
    arr = matrix.to_numpy()[1:, :-1]
    arr = np.ma.array(arr, mask=~np.tri(*arr.shape, dtype=bool))
    cmap = LinearSegmentedColormap.from_list('correlation', ['#315F8C', '#F7F7F5', '#B64C52'])
    norm = TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)
    mesh = ax.imshow(arr, cmap=cmap, norm=norm)
    ax.set_xticks(np.arange(arr.shape[1]), ['Carbon number', *matrix.columns[1:-1]], rotation=53,
                  ha='right', rotation_mode='anchor', fontsize=8)
    ax.set_yticks(np.arange(arr.shape[0]), matrix.index[1:], fontsize=8)
    for tick in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
        if tick.get_text() in KEEP:
            tick.set_color(RETAINED_COLOR)
            tick.set_fontweight('bold')
        elif tick.get_text() in OMIT:
            tick.set_color(EXCLUDED_COLOR)
    ax.tick_params(length=0, pad=2.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i,j in zip(*np.where(~arr.mask)):
        r = float(arr[i,j])
        ax.add_patch(Rectangle((j-.5,i-.5),1,1,fill=False,edgecolor='white',linewidth=.55))
        value = f'{r:.2f}'.replace('-', '−') + ('*' if abs(r)>=THRESHOLD else '')
        ax.text(j,i,value,ha='center',va='center',fontsize=6.9,
                color='white' if abs(r)>=.74 else '#222222')
    cb = fig.colorbar(mesh, cax=fig.add_axes([0.586,0.256,0.013,0.529]),ticks=[-1,-.5,0,.5,1])
    cb.ax.tick_params(labelsize=7.6,length=2.3,pad=2)
    cb.set_label('Pearson r', fontsize=8, labelpad=3)


def draw_classes(fig):
    ax = fig.add_axes([0.688, 0.156, 0.288, 0.662])
    ax.set_axis_off()
    heights = [.187, .143, .143, .143, .146, .143]
    top = 1.0
    for (label,names), color, h in zip(CLASSES.items(), COLORS, heights):
        bottom = top-h
        box = FancyBboxPatch((.005,bottom), .98, h, boxstyle='round,pad=0.005,rounding_size=0.014',
                             transform=ax.transAxes, facecolor=to_rgba(color,.09), edgecolor=to_rgba(color,.42),
                             linewidth=.65, clip_on=False)
        ax.add_patch(box)
        ax.add_patch(Rectangle((.007,bottom+.008),.016,h-.016,transform=ax.transAxes,facecolor=color,linewidth=0))
        ax.text(.060,top-.023,label,transform=ax.transAxes,ha='left',va='top',fontsize=8.4,
                color=color,fontweight='bold')
        ax.text(.94,top-.023,f'n = {len(names)}',transform=ax.transAxes,ha='right',va='top',fontsize=7.5,
                color='#565656')
        per_line = 4 if label == 'PFCA' else 3
        text = '\n'.join(' · '.join(names[j:j+per_line]) for j in range(0,len(names),per_line))
        ax.text(.060,bottom+.019,text,transform=ax.transAxes,ha='left',va='bottom',fontsize=7.65,
                linespacing=1.05,color='#202528')
        top=bottom-.015


def main():
    parser = argparse.ArgumentParser(description='Update the laboratory descriptor screening figure')
    parser.add_argument('current_workbook', type=Path)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    current = unique_compounds(pd.read_excel(args.current_workbook, sheet_name='Lab model'))
    assert len(current) == 21
    assert set(current.index)=={name for members in CLASSES.values() for name in members}
    class_names = dict(enumerate(CLASSES,1))
    for label, members in CLASSES.items():
        assert current.loc[members,CLASS].map(class_names).eq(label).all()
    current['PFAS class label'] = current[CLASS].map(class_names)
    for name, number in CARBON.items():
        current.loc[name,CHAIN] = number
    current.to_csv(out/'Fig_S4_compounds.csv',encoding='utf-8-sig')
    matrix = current[[CHAIN,*DESCRIPTORS]].corr()
    matrix.to_csv(out/'Fig_S4_Pearson_matrix.csv',encoding='utf-8-sig')
    c,d = correlations(current,'Updated Lab (21)')
    c.to_csv(out/'Fig_S4_descriptor_pairs.csv',index=False,encoding='utf-8-sig')
    d.to_csv(out/'Fig_S4_retention_audit.csv',index=False,encoding='utf-8-sig')
    assert d.loc[d.decision=='Retained','abs_r'].lt(THRESHOLD).all()
    assert d.loc[d.decision=='Excluded','abs_r'].ge(THRESHOLD).all()
    print(d.to_string(index=False),flush=True)
    fig=plt.figure(figsize=(7,5.32))
    draw_heatmap(fig,matrix)
    draw_classes(fig)
    for tag,x in [('(a)',.016),('(b)',.644)]:
        fig.text(x,.954,tag,fontsize=12,fontweight='bold',va='top')
    fig.text(.164,.926,'Descriptor correlations',fontsize=9.7,fontweight='bold',va='top')
    fig.text(.164,.881,f'Pearson r across {len(current)} laboratory PFAS compounds\n* |r| ≥ {THRESHOLD:.2f}',fontsize=8,
             linespacing=1.28,va='top',color='#454545')
    fig.text(.164,.808,'Retained in GB',fontsize=7.5,fontweight='bold',va='top',color=RETAINED_COLOR)
    fig.text(.279,.808,'Excluded for redundancy',fontsize=7.5,va='top',color=EXCLUDED_COLOR)
    fig.text(.688,.926,'PFAS functional-group classes',fontsize=9.3,fontweight='bold',va='top')
    fig.text(.688,.881,'Compound-to-class assignment',fontsize=8,va='top',color='#454545')
    fig.savefig(out/'Fig_S4_updated.pdf')
    fig.savefig(out/'Fig_S4_updated.svg')
    fig.savefig(out/'Fig_S4_updated.png',dpi=300)
    fig.savefig(out/'Fig_S4_updated.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
    plt.close(fig)


if __name__=='__main__':
    main()
