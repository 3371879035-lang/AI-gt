"""Audit realized crossfit contracts and assemble model-readable feedback."""
from pathlib import Path
import sys
import numpy as np
import controller as c


def main():
    base=c.WORK/'structural_dream_20260927_r07_crossfit'
    sys.path.insert(0,str(base))
    import research as r
    summaries=[]
    history=c.read(c.HERE/'HISTORY_V1.json')
    by_old={n['id']:n for n in history}
    for fold in ('dev0','dev1','dev2'):
        directory=base/'runs'/fold
        batch=c.read(directory/'BATCH.json'); protocol=c.read(directory/'PROTOCOL.json')
        feedback={n['id']:n for n in c.read(directory/'FEEDBACK.json')['rows']}
        r.verify_hashes(batch['source_hashes']);r.verify_hashes(protocol['inputs'])
        for job in batch['jobs']:
            if job['kind']=='reference': continue
            rp=directory/'jobs'/job['id']/'result.json';result=c.read(rp)
            npz=rp.with_name('prediction.npz');raw=r.verify_result(job,result,protocol,npz)
            meta=result['learner'];seed=job['seed']
            with np.load(directory/'jobs'/f'champion_expert_{seed}'/'prediction.npz') as z, np.load(npz) as a:
                np.testing.assert_array_equal(a['main_eval_predictions'][:,1],z['raw'][:,1])
            assert meta['main_state_before']==meta['main_state_after']
            if job['recipe']['anchor_mode']=='in_sample':
                prior=c.WORK/'structural_dream_20260927_r06_exact'/'runs'/fold/'jobs'/f'E_exact_sparse_residual_s{seed}'/'prediction.npz'
                with np.load(prior) as z: np.testing.assert_array_equal(raw,z['raw'])
            else:
                for stage,allowed in [(meta,set(range(meta['train_rows']))),
                                      (meta['inner'],set(meta['inner_train_indices']))]:
                    all_held=[]
                    for contract in stage['crossfit_contract']:
                        fit=set(contract['fit_indices']);held=set(contract['held_indices'])
                        assert not fit&held and fit|held==allowed
                        assert set(contract['main_selection_train_indices'])|set(contract['main_selection_stop_indices'])==fit
                        all_held.extend(held)
                    assert len(all_held)==len(allowed) and set(all_held)==allowed
            curve=meta['inner']['curve'];selected=meta['residual_selected_epochs']
            summary=dict(id=job['id'],fold=fold,seed=seed,delta=feedback[job['id']]['signed_delta_score'],
                control_delta=feedback[job['id']]['signed_control_improvement'],selected_epochs=selected,
                zero_epoch_no_learned_correction=selected==0,
                fit_time_wmape=result['active_target_diagnostics']['training_wmape'],
                outer_time_wmape=result['active_target_diagnostics']['evaluation_wmape'],
                supervision_anchor_wmape=meta['residual_supervision_anchor_wmape'],
                fitted_main_wmape=meta['full_fit_main_train_wmape'],
                correction_mae=meta['residual_eval_contribution_mae'],
                inner_zero_loss=curve[0]['inner_stop_normalized_mae'],
                inner_selected_loss=next(n['inner_stop_normalized_mae'] for n in curve if n['epoch']==selected),
                residual_parameters=meta['residual_parameters'],clipping=meta['evaluation_clipping'],
                exact_main_preserved=True,crossfit_contract_pass=True,
                source_sha256=c.sha(rp),prediction_sha256=c.sha(npz),seconds=result['seconds'])
            summaries.append(summary)
            if job['recipe']['anchor_mode']=='crossfit':
                parent=f'structural_dream_20260927_r06_exact/{fold}/E_exact_sparse_residual_s{seed}'
                assert parent in by_old and by_old[parent]['completed_at']<job['frozen_at']
                history.append(dict(id=f'{base.name}/{fold}/{job["id"]}',
                    family='attention_crossfit' if job['recipe']['residual_arch']=='attention' else 'affine_crossfit',
                    component='residual_supervision',parent_id=parent,
                    created_at=job['frozen_at'],completed_at=result['completed_at'],
                    world=f'{fold}/{seed}',split_role='development',
                    delta=summary['delta'],gap=50*(summary['outer_time_wmape']-summary['fit_time_wmape']),
                    seconds=result['seconds'],source=str(rp.relative_to(c.WORK)),source_sha256=c.sha(rp),
                    observation_context='Full previous development round available to active model; per-world parent records the mechanism ancestor only.'))
    c.write(base/'BOUNDARY_AND_FEEDBACK.json',dict(rows=summaries,confirmation_used=False,
        scope='All actual fits checked; no claim of eliminating adaptive development overfit.'))
    c.write(c.HERE/'HISTORY_V2.json',history)
    report=c.compare_policies(history,c.read(c.HERE/'POLICY_V1.json'))
    c.write(c.HERE/'POLICY_REPLAY_V2.json',report)
    c.write(c.HERE/'POLICY_V2.json',report['chosen'])
    print('Crossfit/main checks passed:',len(summaries),'actual candidate fits')
    for row in summaries:
        print(row['fold'],row['id'],'delta',round(row['delta'],6),'epochs',row['selected_epochs'],
              'anchor_gap',round(row['supervision_anchor_wmape']-row['fitted_main_wmape'],6))


if __name__=='__main__': main()
