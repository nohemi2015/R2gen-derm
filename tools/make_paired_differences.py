"""Forest plots of paired differences (proposed model minus comparator) with 95% lesion-clustered bootstrap intervals.
Usage: python make_paired_differences.py <stats.csv> <out.pdf> {desc|desc2}"""
import sys, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
d = pd.read_csv(sys.argv[1]).set_index(['model', 'metric'])
ROWS = {'desc': [('proposed - r2gen', 'vs R2Gen (ResNet-101)'), ('proposed - base', 'vs BASE (no memory)'),
                 ('proposed - base_rm', 'vs BASE + RM'), ('proposed - clf', 'vs fine-tuned classifier')],
        'desc2': [('proposed - base', 'vs BASE (no memory)'), ('proposed - base_rm', 'vs BASE + RM'),
                  ('proposed - basewide', 'vs BASE wide\n(matched size, no memory)'), ('proposed - clf', 'vs fine-tuned classifier')]}[sys.argv[3]]
PANELS = [('bleu4', 'BLEU-4 (x100)', 100), ('dx_acc', 'Diagnosis accuracy (points)', 100),
          ('sens', 'Sensitivity, study-defined\nmalignant group (points)', 100), ('spec', 'Specificity, study-defined\nmalignant group (points)', 100)]
BLUE, ORANGE, GREY = '#2E6DB4', '#D9822B', '#8C8C8C'
plt.rcParams.update({'font.size': 13, 'font.family': 'DejaVu Sans'})
fig, axes = plt.subplots(2, 2, figsize=(10, 7.2), sharey=True)
for ax, (m, title, k) in zip(axes.flat, PANELS):
    for i, (row, _) in enumerate(ROWS):
        v, lo, hi = (d.loc[(row, m), c] * k for c in ('value', 'lo', 'hi'))
        col = BLUE if lo > 0 else ORANGE if hi < 0 else GREY
        y = len(ROWS) - 1 - i
        ax.plot([lo, hi], [y, y], color=col, lw=3, solid_capstyle='round')
        ax.plot(v, y, 'o', color=col, ms=9)
    ax.axvline(0, color='black', ls='--', lw=1)
    ax.set_title(title, fontsize=13.5)
    ax.grid(axis='x', color='#DDDDDD', lw=0.8); ax.set_axisbelow(True)
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
for ax in axes[:, 0]:
    ax.set_yticks(range(len(ROWS))); ax.set_yticklabels([r[1] for r in ROWS][::-1])
axes[0, 0].set_ylim(-0.6, len(ROWS) - 0.4)
fig.tight_layout(h_pad=2.0, w_pad=2.0)
fig.savefig(sys.argv[2]); fig.savefig(sys.argv[2].replace('.pdf', '.png'), dpi=110)
