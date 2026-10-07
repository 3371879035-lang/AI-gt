"""Re-fit an inner-frozen recipe on all official training rows, with no test input."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,argparse,time,traceback,importlib,pickle
from pathlib import Path
import numpy as np
import torch
from evidence import ROOT,read,write,sha,checked_load,block_network
torch.set_num_threads(1)
MODULES={'01_PairedMean_Product_PC':('paired_model','PairedModel'),'02_V18_RowContext_Product':('joint_row_model','JointRowModel'),
    '03_V13_FeatureTask_Product':('task_context_model','TaskModel'),'04_V14_Jacobian_Product':('sensitivity_context_model','SensitivityModel'),
    '05_V12_LocalContext_Product':('local_context_model','LocalModel')}
def run(path):
    j=read(path);out=Path(j['out']);out.mkdir(parents=True,exist_ok=True)
    if (out/'RESULT.json').exists() or (out/'FAILED.json').exists():raise RuntimeError('Head job already terminal')
    fd=os.open(out/'RUN.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd);start=time.monotonic()
    try:
        for p,h in j['sources'].items():
            if sha(ROOT/p)!=h:raise ValueError('Frozen head source changed')
        d=checked_load(j['data'],j['data_sha256'])
        if any(k.startswith('query_') for k in d) or not all(k.startswith(('fit_','aug_','e0_','e1_','e2_')) or k=='episode_count' for k in d):raise ValueError('Test/selection input forbidden')
        if len(d['fit_ids'])!=2754 or len(set(d['fit_ids']))!=2754:raise ValueError('This is not an actual full refit')
        block_network();sys.path.insert(0,str(ROOT/'source/adapters'));name,cls=MODULES[j['candidate']];module=importlib.import_module(name)
        from bounded_geometry import configure
        configure();m=getattr(module,cls)(j['graph'],d,j['seed'])
        curves=[]
        def check(step):
            feedback=getattr(m,'feedback',[])
            if feedback:
                last=feedback[-min(50,len(feedback)):];v={k:float(np.mean([f[k] for f in last])) for k in last[0] if k!='step'}
            else:
                x,y,p,b,_=m.training_data;c=m.correction(x[:256],p[:256],b[:256],m.teacher_sizes[:256]);v=dict(training_residual_mae=float(np.abs(y[:256]-p[:256]-c).mean()))
            curves.append(dict(step=step,diagnostic_scope='training FIT only; not validation or model selection',**v));write(out/'TRAINING_CURVES.json',curves)
        if j['steps']:module.optimize(m,j['steps'],check,j['seed'])
        m.mix=j['mix'];m.net.eval();model=out/'model.pkl';m.save(model)
        # Verify no object was accidentally truncated to a research fold.
        with model.open('rb') as f:reloaded=pickle.load(f)
        if not np.array_equal(reloaded.ids,d['fit_ids']) or reloaded.mix!=j['mix']:raise ValueError('Saved full-model identities/mix changed')
        write(out/'RESULT.json',dict(id=j['id'],status='completed',candidate=j['candidate'],origin_fold_recipe=j['origin_fold'],graph=j['graph'],steps=j['steps'],mix=j['mix'],seed=j['seed'],
            full_train_rows=len(m.ids),source_sha256=j['sources'],training_data_sha256=j['data_sha256'],model_sha256=sha(model),
            external_query_or_test_inputs_present=False,epoch_or_mix_selected_using_test=False,all_parameters_initialized_from_scratch=True,
            optimizer_steps=j['steps'],fallback_to_full_T2_parent=j['mix']==0,elapsed_seconds=time.monotonic()-start,official_score=None))
        print(j['id']+' full refit completed; '+str(j['steps'])+' fixed updates',flush=True)
    except Exception:write(out/'FAILED.json',dict(id=j['id'],traceback=traceback.format_exc()));raise
    finally:(out/'RUN.lock').unlink(missing_ok=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);run(p.parse_args().job)
