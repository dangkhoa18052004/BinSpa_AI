"""Figures (descriptive) for part 5. Reads only outputs of hyp.py.
  python -m scripts.c2_operating_point_audit_v1.plots"""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import *

SURF, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
COL = {'B0': INK2, 'A': '#2a78d6', 'B': '#eb6834'}
LS = {'42': '-', '43': '--', '44': ':'}


def style(ax, title, xl, yl):
    ax.set_facecolor(SURF)
    ax.set_title(title, loc='left', fontsize=11, color=INK)
    ax.set_xlabel(xl, color=INK2)
    ax.set_ylabel(yl, color=INK2)
    ax.grid(True, color=GRID, lw=.8)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2)


def series(m):
    if m == 'B0':
        return dict(color=COL['B0'], ls='-', lw=2.2, label='B0')
    return dict(color=COL[m[0]], ls=LS[m[1:]], lw=1.8, label=f'{m[0]} seed {m[1:]}')


def main():
    with session('plots'):
        cv = read_json(RF/'hyp_curves_val40.json')
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), facecolor=SURF)
        for m in ['B0', 'A42', 'A43', 'A44', 'B42', 'B43', 'B44']:
            pts = cv['curves'][m]
            axes[0].plot([p['recall'] for p in pts], [p['precision'] for p in pts], **series(m))
            axes[1].plot([p['FP_per_image'] for p in pts], [p['TP'] for p in pts], **series(m))
        style(axes[0], 'Precision–recall, hypertrophic_scar', 'Recall (TP / 130 GT)', 'Precision (TP / kept predictions)')
        style(axes[1], 'TP vs FP per image, hypertrophic_scar', 'FP per image (FP / 40 images)', 'TP (count, of 130 GT)')
        axes[1].set_xlim(0, 12)
        axes[0].legend(frameon=False, fontsize=9)
        fig.suptitle('Detector level, val40 (S0), P0 top500 before any threshold, project matching IoU 0.5 — descriptive only, no threshold read from these curves',
                     fontsize=9.5, color=INK2, x=.01, ha='left')
        fig.tight_layout(rect=(0, 0, 1, .95))
        fig.savefig(RF/'fig_hyp_pr_tpfp_val40.png', dpi=140, facecolor=SURF)
        plt.close(fig)

        rows = list(csv.DictReader(open(RF/'matched_fp_held_metrics.csv', encoding='utf-8')))
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor=SURF)
        for ax, s in zip(axes, ('S0', 'S3')):
            b = {r['model']: (float(r['FP_per_image']), int(r['TP'])) for r in rows if r['subset'] == s and r['model'] in ('B0_hist', 'B0_refit')}
            same = b['B0_hist'] == b['B0_refit']
            for r in rows:
                if r['subset'] != s or r['seed'] == 'mean':
                    continue
                m = r['model']
                x, y = float(r['FP_per_image']), int(r['TP'])
                if m in ('B0_hist', 'B0_refit'):
                    ax.scatter([x], [y], s=90, marker='s' if m == 'B0_refit' else 'D', facecolor='white' if m == 'B0_hist' else COL['B0'],
                               edgecolor=COL['B0'], lw=1.8, zorder=3)
                    if same and m == 'B0_hist':
                        continue
                    lab = 'B0 refit = B0 historical' if same else ('B0 refit' if m == 'B0_refit' else 'B0 historical')
                    ax.annotate(lab, (x, y), xytext=(-8, 8), textcoords='offset points', fontsize=8.5, color=INK2, ha='right')
                else:
                    ax.scatter([x], [y], s=70, marker='o' if m[0] == 'A' else '^', color=COL[m[0]], edgecolor=SURF, lw=1.5, zorder=3)
                    ax.annotate(m, (x, y), xytext=(6, -10), textcoords='offset points', fontsize=8.5, color=INK2)
            n = 40 if s == 'S0' else 38
            style(ax, f'Pooled held, {s} ({n} images)', 'Held FP per image, hypertrophic_scar', 'Held TP (count)')
        axes[0].scatter([], [], marker='o', color=COL['A'], label='A (RR pool), seeds 42/43/44')
        axes[0].scatter([], [], marker='^', color=COL['B'], label='B (RR + shift pool), seeds 42/43/44')
        axes[0].scatter([], [], marker='s', color=COL['B0'], label='B0 refit (same procedure)')
        axes[0].scatter([], [], marker='D', facecolor='white', edgecolor=COL['B0'], label='B0 historical threshold')
        axes[0].legend(frameon=False, fontsize=8.5, loc='lower right')
        fig.suptitle('Fold-wise matched FP budget: threshold fit on 35 fit images (FP/image ≤ B0 historical on fit), scored on 5 held, pooled over 8 folds. Detector level.',
                     fontsize=9.5, color=INK2, x=.01, ha='left')
        fig.tight_layout(rect=(0, 0, 1, .94))
        fig.savefig(RF/'fig_hyp_matched_fp_held.png', dpi=140, facecolor=SURF)
        plt.close(fig)
        print('PLOTS done')


if __name__ == '__main__':
    main()
