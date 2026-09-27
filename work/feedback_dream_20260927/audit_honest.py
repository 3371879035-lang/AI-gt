"""Audit matched honest experts, actual lineage, and their stopping curves."""
import sys
import numpy as np
import controller as c


def main():
    base=c.WORK/'structural_dream_20260927_r08_honest'
    sys.path.insert(0,str(base));import research as r
    rows=[];curves={};history=c.read(c.HERE/'HISTORY_V2.json');old={n['id']:n for n in history}
    for fold in ('dev0','dev1','dev2'):
        d=base/'runs'/fold;batch=c.read(d/'BATCH.json');protocol=c.read(d/'PROTOCOL.json')
        feedback={v['id']:v for v in c.read(d/'FEEDBACK.json')['rows']}
        r.verify_hashes(batch['source_hashes']);r.verify_hashes(protocol['inputs'])
        for job in batch['jobs']:
            if job['kind']=='reference':continue
            path=d/'jobs'/job['id']/'result.json';result=c.read(path);m=result['learner']
            r.verify_result(job,result,protocol,path.with_name('prediction.npz'))
            parent_path=c.WORK/'structural_dream_20260927_r07_crossfit'/'runs'/fold/'jobs'/f'R07_crossfit_attention_s{job["seed"]}'/'result.json'
            parent_main=c.read(parent_path)['learner']['crossfit_contract']
            expert_rows=[]
            for e in m['experts']:
                fit=set(e['main_fit_indices']);held=set(e['residual_indices'])
                assert not fit&held and fit|held==set(range(len(protocol['fold']['train'])))
                assert e['main_state_before']==e['main_state_after']
                assert e['main_state_before']==parent_main[e['fold']]['fitted_state_sha256']
                assert set(e['main_selection_train_indices'])|set(e['main_selection_stop_indices'])==fit
                if job['recipe']['expert_mode']=='paired_attention':
                    a=set(e['residual_inner_fit_indices']);b=set(e['residual_inner_stop_indices'])
                    assert not a&b and a|b==held
                    curve=e['inner']['curve'];chosen=e['residual']['selected_epochs']
                    assert chosen==e['inner']['selected_epochs']
                    expert_rows.append(dict(expert=e['fold'],selected_epoch=chosen,
                        stop_delta=next(v['inner_stop_normalized_mae'] for v in curve if v['epoch']==chosen)-curve[0]['inner_stop_normalized_mae'],
                        residual_parameters=e['residual']['parameters'],
                        max_abs_log_correction=e['max_abs_eval_log_correction']))
            control=d/'jobs'/job['mechanism_control']
            cm=c.read(control/'result.json')['learner']
            assert [e['main_state_before'] for e in cm['experts']]==[e['main_state_before'] for e in m['experts']]
            with np.load(path.with_name('prediction.npz')) as a,np.load(control/'prediction.npz') as b:
                np.testing.assert_array_equal(a['main_eval_predictions'],b['raw'])
                np.testing.assert_array_equal(a['main_train_predictions'],b['train_predictions'])
            diag=result['active_target_diagnostics'];row=dict(id=job['id'],fold=fold,seed=job['seed'],
                delta=feedback[job['id']]['signed_delta_score'],control_delta=feedback[job['id']]['signed_control_improvement'],
                fit_time_wmape=diag['training_wmape'],outer_time_wmape=diag['evaluation_wmape'],
                experts=expert_rows,correction_mae=m['correction_mae'],seconds=result['seconds'],
                paired_main_control_exact=True,actual_holdout_isolation=True,source_sha256=c.sha(path))
            rows.append(row);curves[f'{fold}/{job["id"]}']=m['experts']
            if job['recipe']['expert_mode']=='paired_attention':
                parent=f'structural_dream_20260927_r07_crossfit/{fold}/R07_crossfit_attention_s{job["seed"]}'
                assert parent in old and old[parent]['completed_at']<job['frozen_at']
                history.append(dict(id=f'{base.name}/{fold}/{job["id"]}',family='attention_honest',
                    component='main_residual_pairing',parent_id=parent,created_at=job['frozen_at'],completed_at=result['completed_at'],
                    world=f'{fold}/{job["seed"]}',split_role='development',delta=row['delta'],
                    gap=50*(row['outer_time_wmape']-row['fit_time_wmape']),seconds=result['seconds'],
                    source=str(path.relative_to(c.WORK)),source_sha256=c.sha(path)))
    c.write(base/'BOUNDARY_AND_FEEDBACK.json',dict(rows=rows,confirmation_used=False))
    c.write(base/'CURVES.json',curves);plot(base,curves)
    c.write(c.HERE/'HISTORY_V3.json',history)
    report=c.compare_policies(history,c.read(c.HERE/'POLICY_V2.json'))
    c.write(c.HERE/'POLICY_REPLAY_V3.json',report);c.write(c.HERE/'POLICY_V3.json',report['chosen'])
    print('Verified actual pair boundaries and identical matched mains for',len(rows),'candidate fits')
    for x in rows:print(x['fold'],x['id'],round(x['delta'],6),'vs control',round(x['control_delta'],6),'epochs',[e['selected_epoch'] for e in x['experts']])


def plot(base,curves,seeds=(260927,260928),prefix='R08_paired_attention'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,6,figsize=(20,10),constrained_layout=True)
    for f,fold in enumerate(('dev0','dev1','dev2')):
        for s,seed in enumerate(seeds):
            experts=curves[f'{fold}/{prefix}_s{seed}']
            for k,e in enumerate(experts):
                ax=axes[k,2*f+s];curve=e['inner']['curve']
                ax.plot([n['epoch'] for n in curve],[n['inner_stop_normalized_mae'] for n in curve],label='stop')
                fit=[n for n in curve if 'inner_fit_normalized_mae' in n]
                ax.plot([n['epoch'] for n in fit],[n['inner_fit_normalized_mae'] for n in fit],ls='--',label='fit')
                ax.axhline(curve[0]['inner_stop_normalized_mae'],color='gray',ls=':',label='zero residual')
                ax.axvline(e['residual']['selected_epochs'],color='black',ls=':',label='selected')
                ax.set_title(f'{fold} / {seed} / expert {k}');ax.grid(alpha=.15)
                if k==2:ax.set_xlabel('Residual epoch')
                if 2*f+s==0:ax.set_ylabel('Normalized MAE')
                if k==0 and f==0 and s==0:ax.legend(fontsize=7)
    fig.savefig(base/'training_curves.png',dpi=135);plt.close(fig)


if __name__=='__main__':main()
