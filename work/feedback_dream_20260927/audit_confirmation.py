"""Same-row local history comparison; official score is not a baseline here."""
import sys
import numpy as np
import controller as c


def main():
    base=c.WORK/'structural_dream_20260927_r09_confirm';d=base/'runs/confirmation'
    sys.path.insert(0,str(base));import research as r
    sys.path.insert(0,str(r.DATA.parent));import core
    p=c.read(d/'PROTOCOL.json');batch=c.read(d/'BATCH.json');decision=c.read(base/'FROZEN_DECISION.json')
    r.verify_hashes(p['inputs']);r.verify_hashes(batch['source_hashes'])
    assert c.sha(base/'neural.py')==decision['neural_source_sha256']
    raw={};receipts=[]
    for job in batch['jobs']:
        f=d/'jobs'/job['id']/'result.json';result=c.read(f)
        raw[job['id']]=r.verify_result(job,result,p,f.with_name('prediction.npz'))
        if job['kind']=='reference':
            prior=c.WORK/'structural_dream_20260927_r04_confirm'/'runs/confirmation/jobs'/job['id']/'prediction.npz'
            with np.load(prior) as a:np.testing.assert_array_equal(raw[job['id']],a['raw'])
        if 'fixed_transfer' in job['id']:
            m=result['learner'];seed=job['seed']
            with np.load(f.with_name('prediction.npz')) as a,np.load(d/'jobs'/f'R09_control_s{seed}'/'prediction.npz') as b:
                np.testing.assert_array_equal(a['current_main_predictions'],b['raw'])
                np.testing.assert_array_equal(a['current_main_train_predictions'],b['train_predictions'])
            for e in m['experts']:
                fit=set(e['main_fit_indices']);held=set(e['residual_indices'])
                assert not fit&held and fit|held==set(range(len(p['fold']['train'])))
                assert e['main_state_before']==e['main_state_after']
                assert not set(e['residual_inner_fit_indices'])&set(e['residual_inner_stop_indices'])
                assert set(e['residual_inner_fit_indices'])|set(e['residual_inner_stop_indices'])==held
            receipts.append(dict(seed=seed,main_exact=True,holdout_isolated=True,
                selected_epochs=[e['residual']['selected_epochs'] for e in m['experts']],
                source_sha256=c.sha(f),prediction_sha256=c.sha(f.with_name('prediction.npz'))))
    y=core.read_train(r.DATA)[['tap_iron','tap_time_len']].to_numpy(float)[p['fold']['valid']]
    with np.load(p['fold']['path']) as a:mdv2=a['pred'].copy()
    def deployed(experts):
        out=mdv2.copy();out[:,1]=.5*mdv2[:,1]+.5*np.mean(experts,0)[:,1]
        return out
    metrics={}
    for mode in ('control','fixed_transfer'):
        metrics[mode+'_four_seed']=r.metric(y,deployed([raw[f'R09_{mode}_s{s}'] for s in decision['seeds']]))
    metrics['current_two_seed_local']=r.metric(y,deployed([raw[f'champion_expert_{s}'] for s in (260927,260928)]))
    old=c.WORK/'structural_dream_20260927_r04_confirm'/'runs/confirmation'
    op=c.read(old/'PROTOCOL.json');ob=c.read(old/'BATCH.json')
    assert p['fold']['train']==op['fold']['train'] and p['fold']['valid']==op['fold']['valid']
    for name,digest in op['inputs'].items():
        if name.startswith('work/v20y_final_20260926/data/'):
            assert p['inputs'][name]==digest
    old_raw=[]
    for seed in (260927,260928):
        name=f'F_product_augmented_joint_s{seed}';j=next(x for x in ob['jobs'] if x['id']==name)
        f=old/'jobs'/name/'prediction.npz'
        old_raw.append(r.verify_result(j,c.read(f.with_name('result.json')),op,f))
    metrics['retained_augmented_sparse_joint_local']=r.metric(y,deployed(old_raw))
    report=dict(metrics=metrics,
        primary_matched_delta=metrics['fixed_transfer_four_seed']['score']-metrics['control_four_seed']['score'],
        versus_retained_local=metrics['fixed_transfer_four_seed']['score']-metrics['retained_augmented_sparse_joint_local']['score'],
        comparison_contract=dict(source='local predictions only',train_rows=p['fold']['train'],eval_rows=p['fold']['valid'],
            seeds_primary=decision['seeds'],same_data_hashes=True,same_time_blend=.5,
            official_score_used_as_reference=False,secondary_seed_counts_differ=True),
        boundaries=receipts,confirmation_used=True,confirmation_is_historically_reused=True,
        results_not_imported_into_policy_replay=True,retuning_after_confirmation=False,
        caveat='Repeated historical confirmation, not a new independent test; no official-performance guarantee.')
    c.write(base/'POOLED_REVIEW.json',report)
    for name in ('BATCH.json','PROTOCOL.json','FEEDBACK.json'):
        dst=base/'evidence/confirmation'/name;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes((d/name).read_bytes())
    print(metrics);print('primary matched local delta',report['primary_matched_delta'],'vs retained local',report['versus_retained_local'])


if __name__=='__main__':main()
