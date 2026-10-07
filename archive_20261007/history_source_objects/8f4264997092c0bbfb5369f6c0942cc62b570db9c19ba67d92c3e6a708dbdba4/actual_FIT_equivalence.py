"""Two actual FIT updates only: ordinary two-forward exact old single-forward."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import json,hashlib,pickle,time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from association_model import create,configs,tree_hash
from recovery_model import Model as OldModel
from column_runtime import state_hash
P=Path(__file__).resolve().parent;O=P.parent/'representation_recovery_v1'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def need(x,m):
    if not x:raise ValueError(m)
def main():
    start=time.time();s=read(O/'SESSION.json');state=read(O/'STATE.json');gate=P/'actual_FIT_short_equivalence';need(not gate.exists(),'Do not repeat recorded actual engineering work');gate.mkdir()
    rows=[]
    with threadpool_limits(1):
        for fold in ('dev0','dev1','dev2'):
            ref=state['jobs']['inner_R_abs0_bypass0_'+fold];rp=Path(ref['last_result']);oldr=read(rp);dpath=s['plans'][fold]['blind_inner'];need(sha(dpath)==s['plans'][fold]['blind_inner_sha256'],'Actual lawful data identity')
            d=dict(np.load(dpath,allow_pickle=False));need(set(d)=={'fit_x','fit_y','fit_ids','query_x','query_ids'},'No actual query truth data')
            need(not set(d['fit_ids'])&set(d['query_ids']),'Real FIT/query identities')
            for name in ('common.py','column_runtime.py','deep_model.py','recovery_model.py'):
                need(sha(P/name)==oldr['sources'][name]==sha(Path(s['snapshot'])/name),'Actual old mathematical source identical')
            old=OldModel(oldr['config']);new=create(configs()[0]);old.bind_ids(d['fit_ids'],d['query_ids']);new.bind_ids(d['fit_ids'],d['query_ids'])
            folder=gate/fold;folder.mkdir();bind_old=dict(data_sha256=sha(dpath),sources=oldr['sources'],fold=fold,stage='engineering_actual_FIT',config=old.config,seed=s['seed']);bind_new=dict(data_sha256=sha(dpath),fold=fold,stage='engineering_actual_FIT',config=new.config,seed=s['seed'])
            old.advance(d['fit_x'],d['fit_y'],2,seed=s['seed'],identity=bind_old,checkpoint_path=folder/'old_singleforward.pkl')
            new.advance(d['fit_x'],d['fit_y'],2,seed=s['seed'],identity=bind_new,checkpoint_path=folder/'new_twoforward.pkl')
            a=pickle.loads((folder/'old_singleforward.pkl').read_bytes());b=pickle.loads((folder/'new_twoforward.pkl').read_bytes())
            need(state_hash(old.net.state_dict())==state_hash(new.net.state_dict()),'Actual tensor trajectory exact')
            need(tree_hash(a['optimizer'])==tree_hash(b['optimizer']),'Actual AdamW moments/step/group state exact')
            need(tree_hash((a['numpy_rng'],a['torch_rng']))==tree_hash((b['numpy_rng'],b['torch_rng'])),'Actual RNG states exact')
            for ae,be in zip(old.events,new.events):
                for key in ('step','query_ID_sha256','support_ID_sha256','FIT_loss','FIT_MAE','auxiliary','row_attention_gradient_norm','feature_attention_gradient_norm','label_gradient_norm'):
                    need(ae[key]==be[key],'Actual FIT risk/gradient/episode exact '+key)
            for ac,bc in zip(old.curves,new.curves):
                for key in ('step','training','auxiliary','actual_parameter_sha256','preprocessing_sha256'):
                    need(ac[key]==bc[key],'Actual complete FIT primary record exact '+key)
            oldcurve=read(rp.parent/'CURVES.json')
            need(old.initial_parameter_sha256==new.initial_parameter_sha256==oldcurve[0]['initial_parameter_sha256'],'Actual old initial state exact')
            need(np.array_equal(old.predict(d['query_x']),new.predict(d['query_x'])),'Actual blind query prediction exact without truth')
            rows.append(dict(fold=fold,actual_updates_per_arm=2,old_ordinary_actual_result=str(rp),old_ordinary_actual_RESULT_sha256=sha(rp),old_sources=oldr['sources'],old_observed_cap=oldr['completed_steps'],
                data_sha256=sha(dpath),source_graph_initialization_risk_gradient_optimizer_RNG_exact=True,query_prediction_exact=True,
                latest_parameter_sha256=state_hash(new.net.state_dict()),optimizer_tree_sha256=tree_hash(b['optimizer']),rng_tree_sha256=tree_hash((b['numpy_rng'],b['torch_rng'])),
                old_gate_checkpoint_sha256=sha(folder/'old_singleforward.pkl'),new_gate_checkpoint_sha256=sha(folder/'new_twoforward.pkl'),
                full_old_trajectory_rebuilt=False,no_equal_actual_FLOPs_claim=True,correct_primary_objective_equivalent=True,deranged_second_forward_diagnostics_only=True))
    result=dict(passed=True,actualfoldchecks=3,updates_per_arm_per_fold=2,engineering_fixture_only_not_new_research_curves=True,new_research_worker_started=False,query_truth_physically_absent=True,outer_truth_opened=False,
        ordinary_prefix_cap_differences_explicit=True,source_hashes={n:sha(P/n) for n in ('association_model.py','recovery_model.py','deep_model.py','column_runtime.py','common.py','worker.py')},
        actual_control_same_data_and_recipe_provenance_checked=True,tensor_gradients_AdamW_RNG_bitexact=True,full_training_trajectory_rebuilt=False,checks=rows,elapsed_seconds=time.time()-start)
    (P/'ACTUAL_FIT_EQUIVALENCE_GATE.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(dict(passed=True,actualfoldchecks=3,updates_per_arm_per_fold=2,elapsed_seconds=time.time()-start),ensure_ascii=False))
if __name__=='__main__':main()
