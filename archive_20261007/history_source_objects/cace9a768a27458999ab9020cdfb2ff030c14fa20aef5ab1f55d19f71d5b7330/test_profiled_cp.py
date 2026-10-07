"""Meaningful synthetic graph, budget, body acceptance and fresh-process gates."""
from pathlib import Path
import os
import json
import subprocess
import tempfile
import hashlib
import sys

HERE=Path(__file__).resolve().parent
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'

def main():
    import psutil
    available=psutil.virtual_memory().available/2**30
    spare=(psutil.cpu_count() or 1)*(1-psutil.cpu_percent(1)/100)
    gate=dict(available_GiB=available,estimated_spare_cores=spare,passed=available>=5.9 and spare>=2)
    if not gate['passed']:
        (HERE/'TEST_REPORT.json').write_text(json.dumps(dict(status='DEFERRED_RESOURCE',gate=gate)),'utf-8')
        print(json.dumps(dict(status='DEFERRED_RESOURCE',gate=gate)));return
    import numpy as np
    import torch
    import profiled_cp_lad as mod
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(1)
    names=['air_volume','cold_air_press','hot_air_press','oxygen','hot_air_temp','coal_rate',
      'humidity','gas_rate','furnace_top_press','upper_press_diff','lower_press_diff',
      'total_press_diff','air_press_ratio','furnace_top_temp_avg','air_speed','furnace_throat_temp',
      'pig','all_quality','consumption','fuel_rate','coke_rate','spout_no']
    rng=np.random.default_rng(37);x=rng.normal(size=(57,22));x[:,-1]=np.arange(len(x))%3
    y=np.c_[500+12*x[:,0]+rng.normal(size=len(x)),120+3*x[:,10]*x[:,20]+rng.normal(size=len(x))]
    parent=np.c_[np.full(len(x),501.),np.full(len(x),121.)]
    qx=x[-9:];qy=y[-9:];qp=parent[-9:];x=x[:48];y=y[:48];parent=parent[:48]
    passed=[]
    with threadpool_limits(limits=1):
        warm,tx,_=mod.warm_model({**mod.DEFAULTS,'warm_epochs':2},x,y,names,17,None)
        head=mod.native_head(warm.net);d=mod.time_design(warm.net,tx).detach().numpy()
        native=warm.predict(x,parent)[:,1]
        assert np.max(abs(native-(warm.yc[1]+warm.ys[1]*(d@head))))<1e-3
        assert d.shape==(48,369)
        for field in np.flatnonzero(warm.net.mask[1].numpy()==0):
            assert not d[:,1+16*field:1+16*(field+1)].any()
        passed.append('same_old_Time_CP_function_and_mask_original_head_backmap')
        base=dict(warm_epochs=2,max_profile_steps=2,max_body_radius=.1,backtracks=3)
        outputs={}
        for arm in ('native','profile_head','profile_body'):
            value=mod.fit_predict({**base,'arm':arm},x,y,parent,qx,qp,names,17,selection_y=qy)
            outputs[arm]=value
            assert np.array_equal(value['prediction'][:,0],qp[:,0])
            assert value['diagnostics']['warm_head_L1_budget']==abs(head).sum()
        passed.append('all_arms_share_same_legal_random_warm_start_and_retain_matching_Iron')
        prof=outputs['profile_head']['curves'][1]
        assert prof['fit_time_wmape']<=outputs['profile_head']['curves'][0]['fit_time_wmape']+1e-7
        assert prof['certificate']['head_L1']<=abs(head).sum()+1e-7
        passed.append('bounded_head_not_worse_than_same_native_head_and_fixed_budget')
        for row in outputs['profile_body']['curves'][2:]:
            assert row['raw_profile_after']<=row['raw_profile_before']+1e-8
            if row['accepted']:assert row['actual_body_radius']>0 and row['raw_profile_after']<row['raw_profile_before']
        assert any(row.get('accepted') for row in outputs['profile_body']['curves'])
        passed.append('nonzero_envelope_body_step_resolves_and_accepts_actual_same_objective_descent')
        zero=mod.fit_predict({**base,'arm':'profile_body','max_profile_steps':0},x,y,parent,qx,qp,names,17,selection_y=qy)
        assert np.array_equal(zero['prediction'],outputs['profile_head']['prediction'])
        passed.append('zero_body_budget_is_exact_frozen_head_control')
        for arm,value in outputs.items():
            fixed=mod.fit_predict({**base,'arm':arm},x,y,parent,qx,qp,names,17,selected_settings=value['selected_settings'])
            assert np.array_equal(fixed['prediction'],value['prediction'])
        passed.append('same_partition_fixed_selected_steps_replay_and_no_refit_query_labels')
        bad=dict(outputs['profile_body']['selected_settings']);bad['epochs']=99
        try:mod.fit_predict(base,x,y,parent,qx,qp,names,17,selected_settings=bad)
        except ValueError:pass
        else:raise AssertionError('Out-of-range refit profile budget accepted')
        stopped_settings={**base,'arm':'profile_body','max_body_radius':0.,'backtracks':1,'epochs':2}
        stopped=mod.fit_predict(base,x,y,parent,qx,qp,names,17,selected_settings=stopped_settings)
        assert stopped['diagnostics']['selected_profile_budget']==2
        assert stopped['diagnostics']['actual_profile_steps_attempted']==1
        assert stopped['diagnostics']['actual_profile_steps_accepted']==0
        assert stopped['diagnostics']['fit_only_stagnation_stop']
        passed.append('reject_invalid_refit_budget_and_distinguish_selected_budget_from_executed_stagnation_stop')
        try:mod.fit_predict({**base,'rank':4},x,y,parent,qx,qp,names,17,selection_y=qy)
        except ValueError:pass
        else:raise AssertionError('Changed CP graph accepted')
        assert outputs['profile_head']['curves'][1]['native_head_dominance_gap']>=-1e-7
        passed.append('frozen_CP_architecture_guard_and_explicit_same_design_native_head_dominance')
        changed=qp.copy();changed[:,1]=9999
        assert np.array_equal(outputs['profile_body']['model'].predict(qx,changed)[:,1],outputs['profile_body']['prediction'][:,1])
        passed.append('parent_Time_does_not_enter_output')
        with tempfile.TemporaryDirectory(prefix='synthetic_',dir=HERE) as folder:
            folder=Path(folder);m=folder/'model.pt';data=folder/'query.npz';out=folder/'prediction.npy'
            outputs['profile_body']['model'].save(m);np.savez_compressed(data,x=qx,parent=qp)
            code='import numpy as np; from profiled_cp_lad import ProfiledCPModel; z=np.load('+repr(str(data))+'); np.save('+repr(str(out))+',ProfiledCPModel.load('+repr(str(m))+').predict(z["x"],z["parent"]))'
            completed=subprocess.run([sys.executable,'-X','utf8','-B','-c',code],cwd=HERE,env=dict(os.environ),capture_output=True,text=True,timeout=60)
            if completed.returncode:raise RuntimeError(completed.stderr)
            assert np.array_equal(np.load(out),outputs['profile_body']['prediction'])
        passed.append('fresh_process_saved_model_prediction_bitwise_reproduction')
    report=dict(status='PASS_SYNTHETIC',resource_gate=gate,tests=passed,tests_passed=len(passed),
      source_hashes={n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in ('profiled_cp_lad.py','bounded_lad.py','tensor_anova.py','model_common.py')},
      actual_data_used=False,formal_training_started=False,candidate=False)
    (HERE/'TEST_REPORT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n','utf-8')
    print(json.dumps(dict(status=report['status'],tests_passed=len(passed))))

if __name__=='__main__':
    main()
