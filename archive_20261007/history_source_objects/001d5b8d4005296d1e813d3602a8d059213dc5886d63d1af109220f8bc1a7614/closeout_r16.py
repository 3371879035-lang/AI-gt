"""Export observed curves and exact compact receipts; never select a submission."""
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STAGE = HERE.parent / 'structural_dream_20260927_r16_conditional'


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    report = json.loads((HERE / 'R16_RESULTS.json').read_text(encoding='utf-8'))
    manifest = {}
    for fold in ('dev0', 'dev1'):
        run = STAGE / 'runs' / fold
        feedback = json.loads((run / 'FEEDBACK.json').read_text(encoding='utf-8'))
        if feedback['status'] != 'completed':
            raise ValueError('Incomplete feedback')
        paths = [run / 'FEEDBACK.json', *sorted((run / 'jobs').glob('*/result.json'))]
        for source in paths:
            dest = HERE / 'evidence/r16' / fold / source.relative_to(run)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest)
            manifest[dest.relative_to(HERE).as_posix()] = dict(
                source=source.relative_to(ROOT).as_posix(),
                sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
    for row, fold in enumerate(('dev0', 'dev1')):
        for col, seed in enumerate((260927, 260928)):
            ax = axes[row, col]
            for mode in ('control', 'softplus', 'spout_offset', 'spout_channels'):
                detail = report['details'][f'{fold}/{mode}_{seed}']
                curve = detail['inner']['curve']
                ax.plot([c['epoch'] for c in curve],
                        [100*c['inner_stop_normalized_mae'] for c in curve], label=mode)
            ax.set(title=f'{fold}, seed {seed}', xlabel='Epoch', ylabel='Inner-stop normalized MAE (%)', ylim=(3, 6))
            ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle('R16: actual inner-stop curves (zoom after initial convergence)')
    fig.tight_layout()
    fig.savefig(HERE / 'R16_CURVES.png', dpi=150)
    plt.close(fig)
    (HERE / 'EVIDENCE_MANIFEST.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'exported_receipts': len(manifest), 'figure': 'R16_CURVES.png'}))


if __name__ == '__main__':
    main()
