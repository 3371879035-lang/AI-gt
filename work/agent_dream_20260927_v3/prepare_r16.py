"""Two evidence-authored roots; freeze two folds before seeing any new score."""
import importlib.util
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1];WORK=HERE.parent
STAGE=WORK/'structural_dream_20260927_r16_conditional'
sys.path.insert(0,str(STAGE))
s=importlib.util.spec_from_file_location('_r16research',STAGE/'research.py');r=importlib.util.module_from_spec(s);s.loader.exec_module(r)

def diagnostic():
    import numpy as np
    import pandas as pd
    sys.path.insert(0,str(WORK/'v20y_final_20260926'));import core
    parent=WORK/'structural_dream_20260927_r14_graph/runs/dev0';p=r.read(parent/'PROTOCOL.json')
    d=core.read_train(WORK/'v20y_final_20260926/data');v=d.iloc[p['fold']['valid']].copy()
    paths=[parent/'jobs'/f'champion_expert_{s}'/'prediction.npz' for s in (260927,260928)]
    pred=np.mean([np.load(path)['raw'][:,1] for path in paths],0);v['error']=v.tap_time_len.to_numpy()-pred
    groups=[]
    for feature in ('total_press_diff','lower_press_diff','hot_air_temp'):
        v['bin']=pd.qcut(v[feature],3,duplicates='drop')
        for (spout,bin_),g in v.groupby(['spout_no','bin'],observed=True):
            groups.append(dict(feature=feature,spout=int(spout),bin=str(bin_),n=len(g),median_error=float(g.error.median())))
    obj=dict(purpose='adaptive reused-dev0 diagnostic only; not independent confirmation',
        source_hashes={str(path.relative_to(REPO)):r.sha(path) for path in paths},groups=groups,
        group_error=[dict(spout=int(k),n=len(g),mean=float(g.error.mean()),median=float(g.error.median())) for k,g in v.groupby('spout_no')])
    r.write(HERE/'R16_RESIDUAL_DIAGNOSTIC.json',obj)

def main():
    diagnostic();created=r.now()
    for fold in ('dev0','dev1'):
        r.FOLD=fold;r.RUN=STAGE/'runs'/fold;p=r.prepare();jobs=[]
        for seed in (260927,260928):
            for mode in ('control','softplus','spout_offset','spout_channels'):
                control=f'spout_offset_{seed}' if mode=='spout_channels' else f'control_{seed}'
                jobs.append(dict(id=f'{mode}_{seed}',module='neural',kind='candidate',seed=seed,
                    mechanism_control=control,hypothesis='Isolate output link and shared neural pressure response conditional on port.',
                    recipe=dict(family='conditional_product',mechanism=mode)))
        r.write(STAGE/f'CANDIDATES_{fold}.json',jobs);r.freeze(jobs)
        for seed in (260927,260928):
            context=dict(baseline=p['baseline'],split=fold,seed=seed,metric='joint_wmape_score_v1',evidence_group=p['evidence_group'])
            history=[]
            if fold=='dev0':
                for old in ('structural_dream_20260927_r14_graph','structural_dream_20260927_r15_topology_transfer'):
                    run=WORK/old/'runs/dev0';f=r.read(run/'FEEDBACK.json')
                    for row in f['rows']:
                        path=run/'jobs'/row['id']/'result.json';z=r.read(path);j=z['proposal'];d=z['active_target_diagnostics']
                        if j['seed']!=seed:continue
                        history.append(dict(id=j['id'],status='completed',split_role='development',context=context,
                            family='learned_topology',component=j['id'],parent_id=j.get('parent_id'),mechanism_control=j['mechanism_control'],
                            created_at=j['frozen_at'],completed_at=z['completed_at'],delta=row['signed_delta_score'],
                            gap=50*(d['evaluation_wmape']-d['training_wmape']),seconds=z['seconds'],
                            result_path=path.relative_to(REPO).as_posix(),result_sha256=r.sha(path)))
            definitions=[('conditional_response','spout_conditional',[f'spout_channels_{seed}'],
                 'Existing Product errors on reused dev0 differ by spout and pressure; shared conditional channel weights may express this without independent per-spout networks.',
                 ['condition pressure and declared pair channel readout on training-centered spout contrast']),
                ('output_link','softplus_link',[f'softplus_{seed}'],
                 'Test whether reduced output-link curvature transfers better than exponential response with matched starting value and slope.',
                 ['replace exponential link with scaled softplus on identical additive coordinates'])]
            props=[]
            for ident,family,ids,hypothesis,operations in definitions:
                props.append(dict(id=f'{ident}_{seed}',family=family,component=ident,parent_id=None,
                    based_on=[h['id'] for h in history],created_at=created,split_role='development',uses_confirmation=False,context=context,
                    hypothesis=hypothesis,falsifier='Fails same-seed Product/control and pooled second-fold comparison; no tuning the observed fold.',
                    operations=operations,batch_path=(r.RUN/'BATCH.json').relative_to(REPO).as_posix(),candidate_job_ids=ids))
            r.write(HERE/f'R16_REQUEST_{fold}_{seed}.json',dict(schema_version=1,round_id=f'r16_{fold}_{seed}',
                cutoff=r.now(),proposal_budget=2,context=context,policy=dict(id='v2_lineage_causal',stall_patience=2,edit_budget=2,protected_novel_slots=1),
                history=history,proposals=props,resource_policy={}))
    print('Frozen two folds x (8 mechanism jobs + 2 references), no observed R16 outcomes.')
if __name__=='__main__':main()
