"""Report every predeclared fresh seed, with matched controls and no selection."""
import sys
import numpy as np
import controller as c
from composition import transfer
from audit_honest import plot


def main():
    base=c.WORK/'structural_dream_20260927_r09_verify'
    sys.path.insert(0,str(base));import research as r
    sys.path.insert(0,str(r.DATA.parent));import core
    yall=core.read_train(r.DATA)[['tap_iron','tap_time_len']].to_numpy(float)
    ys=[];arrays={};curves={};folds=[];boundaries=[]
    for fold in ('dev0','dev1','dev2'):
        d=base/'runs'/fold;p=c.read(d/'PROTOCOL.json');batch=c.read(d/'BATCH.json')
        r.verify_hashes(p['inputs']);r.verify_hashes(batch['source_hashes'])
        with np.load(p['fold']['path']) as z:mdv2=z['pred'].copy()
        raw={}
        for job in batch['jobs']:
            f=d/'jobs'/job['id']/'result.json';result=c.read(f)
            raw[job['id']]=r.verify_result(job,result,p,f.with_name('prediction.npz'))
            if job['kind']=='reference':
                prior=c.WORK/'structural_dream_20260927_r08_honest'/'runs'/fold/'jobs'/job['id']/'prediction.npz'
                with np.load(prior) as z:np.testing.assert_array_equal(raw[job['id']],z['raw'])
            if 'fixed_transfer' in job['id']:
                m=result['learner'];seed=job['seed']
                control=d/'jobs'/f'R09_control_s{seed}'/'prediction.npz'
                with np.load(f.with_name('prediction.npz')) as a,np.load(control) as b:
                    np.testing.assert_array_equal(a['current_main_predictions'],b['raw'])
                    np.testing.assert_array_equal(a['current_main_train_predictions'],b['train_predictions'])
                for e in m['experts']:
                    fit=set(e['main_fit_indices']);held=set(e['residual_indices'])
                    assert not fit&held and fit|held==set(range(len(p['fold']['train'])))
                    assert e['main_state_before']==e['main_state_after']
                    assert set(e['residual_inner_fit_indices'])|set(e['residual_inner_stop_indices'])==held
                    assert not set(e['residual_inner_fit_indices'])&set(e['residual_inner_stop_indices'])
                curves[f'{fold}/{job["id"]}']=m['experts']
                boundaries.append(dict(id=job['id'],fold=fold,matched_main_exact=True,holdout_isolated=True,
                    active_diagnostics=result['active_target_diagnostics'],
                    selected_epochs=[e['residual']['selected_epochs'] for e in m['experts']],
                    source_sha256=c.sha(f),prediction_sha256=c.sha(f.with_name('prediction.npz'))))
        current=np.mean([raw[f'champion_expert_{s}'] for s in (260927,260928)],0)
        fp={}
        for seed in (260929,260930):
            for mode in ('control','fixed_transfer'):
                key=f'{mode}_{seed}';pred=mdv2.copy();pred[:,1]=.5*mdv2[:,1]+.5*raw[f'R09_{mode}_s{seed}'][:,1]
                fp[key]=pred
        for mode in ('control','fixed_transfer'):
            fp[mode+'_new_seed_pair']=np.mean([fp[f'{mode}_{s}'] for s in (260929,260930)],0)
        # All four seeds are included, never the best two. This is descriptive.
        old=c.WORK/'structural_dream_20260927_r08_honest'/'runs'/fold/'jobs'
        old_transfers=[]
        for seed in (260927,260928):
            with np.load(old/f'champion_expert_{seed}'/'prediction.npz') as a,np.load(old/f'R08_paired_attention_s{seed}'/'prediction.npz') as b,np.load(old/f'R08_main_only_s{seed}'/'prediction.npz') as m:
                old_transfers.append(transfer(a['raw'],b['raw'],m['raw']))
        for mode,old_values in [('control',current),('fixed_transfer',np.mean(old_transfers,0))]:
            new=np.mean([raw[f'R09_{mode}_s{s}'] for s in (260929,260930)],0)
            pred=mdv2.copy();pred[:,1]=.5*mdv2[:,1]+.5*((old_values+new)/2)[:,1]
            fp[mode+'_all_four']=pred
        ref=mdv2.copy();ref[:,1]=.5*mdv2[:,1]+.5*current[:,1];fp['current_reference']=ref
        y=yall[p['fold']['valid']];ys.append(y)
        for key,value in fp.items():arrays.setdefault(key,[]).append(value)
        folds.append(dict(fold=fold,metrics={key:r.metric(y,value) for key,value in fp.items()}))
        for name in ('BATCH.json','PROTOCOL.json','FEEDBACK.json'):
            out=base/'evidence'/fold/name;out.parent.mkdir(parents=True,exist_ok=True);out.write_bytes((d/name).read_bytes())
    metrics={key:r.metric(np.concatenate(ys),np.concatenate(values)) for key,values in arrays.items()}
    deltas={str(seed):metrics[f'fixed_transfer_{seed}']['score']-metrics[f'control_{seed}']['score'] for seed in (260929,260930)}
    for name in ('new_seed_pair','all_four'):
        deltas[name]=metrics['fixed_transfer_'+name]['score']-metrics['control_'+name]['score']
    report=dict(metrics=metrics,matched_deltas=deltas,folds=folds,confirmation_used=False,
        no_seed_selection=True,no_retuning=True,policy_reward_imported=False,
        caveat='New randomness only; shared repeatedly-used historical development data. No official prediction guarantee.')
    c.write(base/'POOLED_REVIEW.json',report);c.write(base/'BOUNDARY_AND_FEEDBACK.json',boundaries)
    c.write(base/'CURVES.json',curves);plot(base,curves,seeds=(260929,260930),prefix='R09_fixed_transfer')
    print('Matched new-seed deltas:',deltas)
    print('New seed pair score:',metrics['fixed_transfer_new_seed_pair']['score'])
    print('All four score:',metrics['fixed_transfer_all_four']['score'],'four-seed control:',metrics['control_all_four']['score'])


if __name__=='__main__':main()
