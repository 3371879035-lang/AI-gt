"""Pool the three frozen development folds and inspect paired fit identity.

Post-run audit only. Does not train, select epochs, access confirmation/test
labels, change predictions, or promote an official submission.
"""
import json
from pathlib import Path
import numpy as np
import research as r


def main():
    import sys
    sys.path.insert(0, str(r.DATA.parent))
    import core
    data = core.read_train(r.DATA)
    all_y = data[['tap_iron', 'tap_time_len']].to_numpy(float)
    ys, refs, indices = [], [], []
    predictions, curves, identities, folds = {}, {}, [], []
    for fold in ('dev0', 'dev1', 'dev2'):
        run = r.HERE/'runs'/fold
        p, batch = r.read(run/'PROTOCOL.json'), r.read(run/'BATCH.json')
        r.verify_hashes(p['inputs'])
        r.verify_hashes(batch['source_hashes'])
        va = np.asarray(p['fold']['valid'])
        y = all_y[va]
        with np.load(p['fold']['path']) as z:
            mdv2 = z['pred'].copy()
        raw, results = {}, {}
        for j in batch['jobs']:
            result = r.read(run/'jobs'/j['id']/'result.json')
            raw[j['id']] = r.verify_result(j, result, p, run/'jobs'/j['id']/'prediction.npz')
            results[j['id']] = result
        ref = mdv2.copy()
        ref[:, 1] = .5*mdv2[:, 1] + .5*np.mean([raw[f'champion_expert_{s}'] for s in p['baseline_expert_seeds']], axis=0)[:, 1]
        ys.append(y); refs.append(ref); indices.extend(va.tolist())
        folds.append(dict(fold=fold, baseline=r.metric(y, ref), candidates=r.read(run/'FEEDBACK.json')['rows']))
        for j in batch['jobs']:
            if j.get('kind') == 'reference':
                continue
            ident = j['id']
            predictions.setdefault(ident, []).append(r.deploy(raw[ident], ref, mdv2, j['recipe']['target_scope']))
            m = results[ident]['learner']
            if j['module'] == 'distribution':
                curves[f'{fold}/{ident}'] = dict(selected_epochs=m['selected_epochs'], inner=m['inner']['curve'], final=m['curve'])
            else:
                curves[f'{fold}/{ident}'] = dict(pairs=m['pair_curves'], selected_epochs=[t['selected_epochs'] for t in m['pair_traces']])
        for target in ('iron', 'time'):
            a = results[f'D_{target}_matched']['learner']
            b = results[f'D_{target}_full_refit_shift']['learner']
            # Full-teacher shift may change outputs, never correction fitting.
            assert a['pair_curves'] == b['pair_curves']
            for trace in a['pair_traces']:
                t, c = set(trace['teacher_train_indices']), set(trace['corrector_train_indices'])
                it, iv = set(trace['inner_train_indices']), set(trace['inner_stop_indices'])
                assert not t & c and not it & iv and it | iv == c
                assert t | c == set(range(len(p['fold']['train'])))
            identities.append(dict(fold=fold, target=target, equal_fit_and_stopping=True, all_pair_boundaries_disjoint=True))
    assert len(indices) == len(set(indices)) == 2065
    truth, baseline = np.concatenate(ys), np.concatenate(refs)
    score = r.metric(truth, baseline)
    rows = []
    for ident, arrays in predictions.items():
        m = r.metric(truth, np.concatenate(arrays))
        rows.append(dict(id=ident, pooled_metrics=m, delta=m['score']-score['score'],
            fold_deltas=[next(x['signed_delta_score'] for x in f['candidates'] if x['id']==ident) for f in folds]))
    schedulers=[]
    for path in (r.HERE/'runs/dev0/scheduler', r.HERE/'runs/dev12_scheduler'):
        state=r.read(path/'STATE.json'); events=r.read(path/'EVENTS.json')
        samples=[s for file in (path/'resource_samples').glob('*.json') for s in r.read(file)]
        schedulers.append(dict(path=str(path.relative_to(r.HERE)), status=state['status'], counts=state['counts'],
            elapsed_seconds=state['updated_at']-state['started_at'],
            peak_workers=max(e.get('concurrent_workers',0) for e in events),
            minimum_available_gib=min(s['resources']['available_gib'] for s in samples),
            peak_worker_rss_gib=max(s['resources']['own_rss_gib'] for s in samples), policy=state['policy']))
    report=dict(baseline=score, candidates=rows, schedulers=schedulers, identities=identities,
        jobs=30, candidate_recipes=8, candidate_fold_evaluations=24, reference_evaluations=6,
        official_best=96.5011, official_promotion=False, candidate_seed=260927,
        data_boundary='2065 disjoint but repeatedly reused development rows. No fresh confirmation or official score claim.',
        decision='No candidate beats the pooled current reference; no new submission package. Retain negative evidence and redirect structures.',
        source_batch_sha256={f:r.sha(r.HERE/'runs'/f/'BATCH.json') for f in ('dev0','dev1','dev2')})
    r.write(r.HERE/'POOLED_REVIEW.json',report)
    r.write(r.HERE/'CURVE_EVIDENCE.json',curves)
    evidence=r.HERE/'evidence'
    for f in ('dev0','dev1','dev2'):
        for name in ('BATCH.json','PROTOCOL.json','FEEDBACK.json'):
            dst=evidence/f/name; dst.parent.mkdir(parents=True,exist_ok=True)
            dst.write_bytes((r.HERE/'runs'/f/name).read_bytes())
    plot(curves)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def plot(curves):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes=plt.subplots(2,3,figsize=(13,7),constrained_layout=True)
    for col,fold in enumerate(('dev0','dev1','dev2')):
        for name,color in (('C2_median_mae','tab:blue'),('C2_auxiliary_quantiles','tab:orange')):
            m=curves[f'{fold}/{name}']; c=m['inner']
            axes[0,col].plot([v['epoch'] for v in c],[v['inner_stop_normalized_mae'] for v in c],label=name.replace('C2_',''),color=color)
            axes[0,col].axvline(m['selected_epochs'],ls=':',color=color,alpha=.6)
        axes[0,col].set_title(f'{fold}: additive median inner stop')
        for k,p in enumerate(curves[f'{fold}/D_time_matched']['pairs']):
            c=p['inner']['curve']; epochs=[v['epoch'] for v in c]
            color=f'C{k}'
            axes[1,col].plot(epochs,[v['inner_stop_normalized_mae'] for v in c],label=f'pair {k} inner',color=color)
            axes[1,col].plot(epochs,[v['train_normalized_mae'] for v in c],ls='--',alpha=.6,color=color)
        axes[1,col].set_title(f'{fold}: fixed-teacher correction')
    for ax in axes.flat:
        ax.set_xlabel('Epoch'); ax.set_ylabel('Normalized MAE'); ax.legend(fontsize=7); ax.grid(alpha=.2)
    fig.savefig(r.HERE/'training_curves.png',dpi=140)
    plt.close(fig)


if __name__=='__main__':
    main()
