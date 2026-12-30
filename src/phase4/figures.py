"""Offline plots of prespecified statistics. Never choose seeds, shifts or checkpoints."""
import numpy as np

from .plan import CELLS


def figures(root, result):
    from matplotlib.figure import Figure

    def save(fig, name):
        with (root/name).open('xb') as out:
            fig.savefig(out, format='png', dpi=150, facecolor='white')

    colors = ('#A64320', '#166479')
    fig = Figure(figsize=(10,4), layout='constrained')
    for ax, (h, stats), color in zip(fig.subplots(1,2), result['primary'].items(), colors):
        ax.axhline(0, ls=':', color='0.5')
        ax.scatter(range(8), stats['by_id_pp'], c=color)
        ax.axhline(stats['pp'], color=color, label='Paired mean')
        ax.set(title=f"{h} · {stats['arm']} · {stats['contrast'].split('_')[0].title()}",
               xlabel='Initialization ID', ylabel='DAgger − matched BC (pp)', xticks=range(8))
        ax.legend(frameon=False)
    fig.suptitle('Joint survival at tick 100')
    save(fig, 'paired.png')

    fig = Figure(figsize=(11,6), layout='constrained')
    pred = result['prediction']
    for j, (ax, (arch, method)) in enumerate(zip(fig.subplots(2,3,sharey=True).flat, CELLS)):
        x, y = [100*np.asarray(pred[k][j]) for k in ('heldout','joint')]
        ax.scatter(x, y, c=colors[j//3])
        for i, p in enumerate(zip(x,y)):
            ax.annotate(str(i), p, xytext=(4,2), textcoords='offset points', fontsize=8)
        ax.set(title=f'{arch.title()} · {method}', ylim=(-3,103))
    fig.supxlabel('Held-out action accuracy (%)')
    fig.supylabel('Fresh-layout joint survival (%)')
    fig.suptitle('All 48 endpoints by initialization ID')
    save(fig, 'prediction.png')

    fig = Figure(figsize=(13,6), layout='constrained')
    for ax, (arm, arch) in zip(fig.subplots(2,4).flat,
                               [(s,a) for a in ('original','deep') for s in ('C1','C2','C3','C4')]):
        ax.axhline(0, color='0.7', lw=.7)
        ax.axvline(0, color='0.7', lw=.7)
        for trace, color, marker in zip(('common','autonomous'),colors,('o','x')):
            vals = result['coverage_association'][f'{arm}/{arch}/{trace}']
            ax.scatter(vals['x'],vals['y'],c=color,label=trace,marker=marker,alpha=.8)
        ax.set_title(f'{arch.title()} · {arm}')
    fig.axes[0].legend(frameon=False, fontsize=8)
    fig.supxlabel('Change in training coverage gap (pp)')
    fig.supylabel('Change in joint survival gap (pp)')
    fig.suptitle('DAgger − matched BC under each shift relative to paired A')
    save(fig, 'coverage.png')
