"""Actual worker selection/refit boundary with bounded one-epoch engineering fit."""
from pathlib import Path
import os
import sys
import json
import hashlib
import subprocess
import tempfile
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'

def main():
    import psutil
    available=psutil.virtual_memory().available/2**30
    spare=(psutil.cpu_count() or 1)*(1-psutil.cpu_percent(1)/100)
    gate=dict(available_GiB=available,spare_cores=spare,passed=available>=5.9 and spare>=2)
    if not gate['passed']:
        print(json.dumps(dict(status='DEFERRED_RESOURCE',gate=gate)));return
    import numpy as np
    import profiled_cp_lad as mod
    sys.path.append(str(ROOT))
    from worker_template import learning_calls
    with np.load(ROOT/'data/dataset.npz',allow_pickle=False) as z:
        x,y,names=z['X'].astype(float),z['y'].astype(float),z['names'].tolist()
    with np.load(ROOT/'data/parents_w07/dev0/predictions.npz',allow_pickle=False) as z:
        indices={k:z[k].astype(int) for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')}
        parents={k:z[k].copy() for k in ('selection_train_oof','selection_valid_pred','train_oof','valid_pred')}
    smokes=[]
    for arm in ('native','profile_head','profile_body'):
        selected,final=learning_calls(mod,dict(arm=arm,warm_epochs=1,max_profile_steps=1),x,y,parents,names,indices,261003)
        with tempfile.TemporaryDirectory(prefix='worker_smoke_',dir=HERE) as directory:
            directory=Path(directory);mp=directory/'model.pt';qp=directory/'query.npz';pp=directory/'prediction.npy'
            final['model'].save(mp)
            np.savez_compressed(qp,x=x[indices['valid_idx']],parent=parents['valid_pred'])
            code='import numpy as np; from profiled_cp_lad import ProfiledCPModel; z=np.load('+repr(str(qp))+'); np.save('+repr(str(pp))+',ProfiledCPModel.load('+repr(str(mp))+').predict(z["x"],z["parent"]))'
            p=subprocess.run([sys.executable,'-X','utf8','-B','-c',code],cwd=HERE,capture_output=True,text=True,env=dict(os.environ),timeout=60)
            if p.returncode:raise RuntimeError(p.stderr)
            assert np.array_equal(np.load(pp),final['prediction'])
        assert np.isfinite(final['prediction']).all() and (final['prediction']>0).all()
        assert np.array_equal(final['prediction'][:,0],parents['valid_pred'][:,0])
        for stage in (selected,final):
            for row in stage['curves']:
                if row.get('accepted'):
                    assert row['raw_profile_after']<row['raw_profile_before'] and row['actual_body_radius']>0
                if 'certificate' in row:
                    assert row['certificate']['head_L1']<=stage['diagnostics']['warm_head_L1_budget']+1e-7
        smokes.append(dict(arm=arm,selected_settings=selected['selected_settings'],cold_process_bitwise_equal=True,
            selection_curves=selected['curves'],refit_curves=final['curves'],
            selection_diagnostics=selected['diagnostics'],refit_diagnostics=final['diagnostics'],
            outer_labels_passed_to_refit=False,positive_finite=True,parent_Iron_bitwise_same=True))
    report=dict(status='PASS_BOUNDED_ACTUAL_WORKER_ENGINEERING',resource_gate=gate,
        smokes=smokes,fit_budget_override='One warm epoch / one profile step, engineering only; no candidate score evaluated.',
        worker_sha256=hashlib.sha256((ROOT/'worker_template.py').read_bytes()).hexdigest(),
        source_hashes={n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in ('profiled_cp_lad.py','bounded_lad.py','tensor_anova.py','model_common.py')},
        query_labels_used_for_refit=False,official_receipts_used=False,formal_training_started=False,
        no_candidate=True)
    (HERE/'WORKER_SMOKE.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n','utf-8')
    print(json.dumps(dict(status=report['status'],arms=3,cold_process_bitwise_equal=True)))

if __name__=='__main__':main()
