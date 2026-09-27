"""Read actual development feedback, keep all negatives, compare local to local."""
from pathlib import Path
import importlib.util
import json
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
WORK=HERE.parent
spec=importlib.util.spec_from_file_location('controller',WORK/'feedback_dream_20260927/controller.py')
c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)

def main():
    name=sys.argv[1];base=WORK/name
    log_mode='r11_' in name
    r=c.read(base/'POOLED_REVIEW.json');curves={}
    history=c.read(HERE/'HISTORY_R10.json') if log_mode else c.read(WORK/'feedback_dream_20260927/HISTORY_V3.json')
    controls=[]
    for fold in ('dev0','dev1','dev2'):
        root=base/'runs'/fold;batch=c.read(root/'BATCH.json');feedback=c.read(root/'FEEDBACK.json')
        rows={x['id']:x for x in feedback['rows']}
        for job in batch['jobs']:
            if job['kind']=='reference':continue
            p=root/'jobs'/job['id']/'result.json';result=c.read(p);m=result['learner']
            curves[fold+'/'+job['id']]=dict(path=m['inner_path'],selected_alpha=m['selected_alpha'],
                solver=m['solver'],basis_dimensions=m['basis_dimensions'],fit_count=m['fit_count'],
                active_target=result['active_target_diagnostics'],result_sha256=c.sha(p))
            parent_id=(f'structural_dream_20260927_r10b_smooth/{fold}/'+job['recipe']['representation']+
                       '_smooth_absolute_s'+str(job['seed'])) if log_mode else None
            history.append(dict(id=f'{name}/{fold}/{job["id"]}',family='joint_log_spline' if log_mode else 'joint_convex_spline',
                component=job['recipe']['representation']+'_'+job['recipe'].get('log_weighting',job['recipe']['loss']),
                parent_id=parent_id,mechanism_control=job['mechanism_control'],
                lineage_note='Actual earlier raw-coordinate parent' if log_mode else 'Independent-origin proposal; factorial control is not discovery parent',
                created_at=job['frozen_at'],completed_at=result['completed_at'],split_role='development',
                world=f'{fold}/{job["seed"]}',delta=rows[job['id']]['signed_delta_score'],
                gap=50*(result['active_target_diagnostics']['evaluation_wmape']-result['active_target_diagnostics']['training_wmape']),
                seconds=result['seconds'],source=str(p.relative_to(WORK)),source_sha256=c.sha(p)))
    scores={x['id']:x['metrics']['score'] for x in r['rows']}
    first,second=('uniform','target') if log_mode else ('squared','smooth_absolute')
    for seed in ('s260927','s260928','two_seed'):
        for structure in ('product','tensor'):
            a=structure+'_'+first+'_'+seed;b=structure+'_'+second+'_'+seed
            controls.append(dict(effect='objective',control=a,candidate=b,delta=scores[b]-scores[a]))
        for loss in (first,second):
            a='product_'+loss+'_'+seed;b='tensor_'+loss+'_'+seed
            controls.append(dict(effect='representation',control=a,candidate=b,delta=scores[b]-scores[a]))
    c.write(base/'SMOOTH_REVIEW.json',dict(local_factorial_contrasts=controls,training=curves,
        source_note='Alpha regularization paths are not epoch training curves; reported gradient verifies numerical completion.',
        no_official_score_delta=True,confirmation_scored=False))
    if log_mode:
        old=WORK/'structural_dream_20260927_r10b_smooth'
        oldreview=c.read(old/'POOLED_REVIEW.json');oldscore={x['id']:x['metrics']['score'] for x in oldreview['rows']}
        for fold in ('dev0','dev1','dev2'):
            a=c.read(old/'runs'/fold/'PROTOCOL.json');b=c.read(base/'runs'/fold/'PROTOCOL.json')
            assert a['evidence_group']==b['evidence_group']
            assert a['fold']['train']==b['fold']['train'] and a['fold']['valid']==b['fold']['valid']
        transfer=[]
        for rep in ('product','tensor'):
            for seed in ('s260927','s260928','two_seed'):
                parent=rep+'_smooth_absolute_'+seed;child=rep+'_uniform_'+seed
                transfer.append(dict(parent=parent,candidate=child,local_delta=scores[child]-oldscore[parent],
                    raw_parent_score=oldscore[parent],log_child_score=scores[child]))
        c.write(base/'COORDINATE_COMPARISON.json',dict(rows=transfer,matched_data_rows_seeds_and_deployment=True,
            caution='Coordinate and corresponding absolute-loss geometry change together; not an isolated loss-only ablation.'))
    suffix='R11' if log_mode else 'R10'
    c.write(HERE/f'HISTORY_{suffix}.json',history)
    replay=c.compare_policies(history,c.read(WORK/'feedback_dream_20260927/POLICY_V3.json'))
    c.write(HERE/f'POLICY_REPLAY_{suffix}.json',replay)
    plot(base,curves)
    print(json.dumps(dict(contrasts=[v for v in controls if v['candidate'].endswith('two_seed')],
        selected_policy=replay['chosen'],rows=[x for x in r['rows'] if x['id'].endswith('two_seed')]),indent=2))

def plot(base,curves):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(14,8))
    fig.subplots_adjust(left=.065,right=.985,bottom=.085,top=.94,wspace=.25,hspace=.33)
    for row,seed in enumerate((260927,260928)):
        for col,fold in enumerate(('dev0','dev1','dev2')):
            ax=axes[row,col]
            for ident,m in curves.items():
                if not ident.startswith(fold+'/') or not ident.endswith(str(seed)):continue
                p=m['path'];label=ident.split('/')[1].rsplit('_s',1)[0]
                line=ax.semilogx([a['alpha'] for a in p],[a['inner_stop_normalized_mae'] for a in p],label=label)[0]
                ax.semilogx([a['alpha'] for a in p],[a['train_normalized_mae'] for a in p],ls='--',alpha=.5,color=line.get_color())
                chosen=next(a for a in p if a['alpha']==m['selected_alpha'])
                ax.plot(chosen['alpha'],chosen['inner_stop_normalized_mae'],'o',color=line.get_color())
            ax.set_title(f'{fold}, seed {seed}');ax.set_xlabel('Smoothing alpha');ax.set_ylabel('Normalized MAE')
            ax.grid(alpha=.2);ax.legend(fontsize=6)
    fig.savefig(base/'regularization_paths.png',dpi=140);plt.close(fig)

if __name__=='__main__':main()
