"""Fit-only nonzero-step serving gate; the forced budget is not a chosen candidate."""
from pathlib import Path
import os,sys,json,hashlib,tempfile,subprocess
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'


def main():
    import psutil
    available=psutil.virtual_memory().available/2**30
    spare=(psutil.cpu_count() or 1)*(1-psutil.cpu_percent(1)/100)
    gate=dict(available_GiB=available,spare_cores=spare,passed=available>=5.9 and spare>=2)
    if not gate['passed']:print(json.dumps(dict(status='DEFERRED_RESOURCE',gate=gate)));return
    import numpy as np
    import cross_transfer_cp as mod
    with np.load(ROOT/'data/dataset.npz',allow_pickle=False) as z:
        x,y,names=z['X'].astype(float),z['y'].astype(float),z['names'].tolist()
    with np.load(ROOT/'data/parents_w07/dev0/predictions.npz',allow_pickle=False) as z:
        a,b=z['train_idx'].astype(int),z['valid_idx'].astype(int)
        fitparent,qparent=z['train_oof'].copy(),z['valid_pred'].copy()
    result=mod.fit_predict({'arm':'cross_body'},x[a],y[a],fitparent,x[b],qparent,names,261003,
        selected_settings={**mod.DEFAULTS,'epochs':1})
    assert result['diagnostics']['actual_steps_accepted']==1
    assert not any('selection_time_wmape' in row for row in result['curves'])
    with tempfile.TemporaryDirectory(prefix='accepted_cold_',dir=HERE) as td:
        td=Path(td);mp=td/'model.pt';qp=td/'query.npz';pp=td/'pred.npy'
        result['model'].save(mp);np.savez_compressed(qp,x=x[b],parent=qparent)
        code='import numpy as np; from profiled_cp_lad import ProfiledCPModel; q=np.load('+repr(str(qp))+'); np.save('+repr(str(pp))+',ProfiledCPModel.load('+repr(str(mp))+').predict(q["x"],q["parent"]))'
        p=subprocess.run([sys.executable,'-X','utf8','-B','-c',code],cwd=HERE,capture_output=True,text=True,timeout=60,env=dict(os.environ))
        if p.returncode:raise RuntimeError(p.stderr)
        assert np.array_equal(np.load(pp),result['prediction'])
    report=dict(status='PASS_FIT_ONLY_ACCEPTED_BODY_COLD_LOAD',resource_gate=gate,
        forced_engineering_budget=1,query_labels_read_or_used=False,actual_accepted=1,
        cold_process_bitwise_equal=True,fit_curves=result['curves'],diagnostics=result['diagnostics'],
        not_internally_selected_candidate=True,outer_score_evaluated=False,
        source_sha256=hashlib.sha256((HERE/'cross_transfer_cp.py').read_bytes()).hexdigest())
    (HERE/'ACCEPTED_BODY_COLD.json').write_text(json.dumps(report,indent=2)+'\n','utf-8')
    print(json.dumps(dict(status=report['status'],actual_accepted=1,cold_process_bitwise_equal=True)))


if __name__=='__main__':main()
