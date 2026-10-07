"""Bounded dev0 worker/API smoke; cold reload uses no labels or external files."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text('utf-8-sig'))
def import_path(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module);return module

def cold_verify(folder):
    # This branch runs in a fresh Python process. No dataset or manifest is read.
    import rate_solved_first as module
    folder=Path(folder);rows=[]
    for case in read(folder/'cases.json'):
        p=folder/case['inputs'];m=folder/case['model']
        with np.load(p,allow_pickle=False) as d:
            model=module.RateSolvedModel.load(m)
            actual=model.predict(d['query_x'],d['query_parent'])
            train=model.predict(d['fit_x'],d['fit_parent'])
            rate=model.rate_prediction(d['query_x'])
            assert np.array_equal(actual,d['expected_query'])
            assert np.array_equal(train,d['expected_fit'])
            assert np.array_equal(rate,d['expected_rate'])
            rows.append(dict(arm=case['arm'],entire_query_prediction_bitwise=True,
                entire_fit_prediction_bitwise=True,entire_rate_prediction_bitwise=True,
                query_rows=len(actual),fit_rows=len(train),model_sha256=sha(m),inputs_sha256=sha(p)))
    print(json.dumps(dict(status='PASS',fresh_process=True,labels_read=False,
                         warm_paths_or_manifests_read=False,cases=rows)))

def main():
    import torch
    import rate_solved_first as module
    tick=time.monotonic();torch.set_num_threads(1)
    freeze=read(HERE/'FROZEN_DEPTH2_PROPOSALS.json')
    for name,digest in freeze['source_files'].items():
        assert sha(HERE/name)==digest,('Changed frozen source',name)
    worker_path=ROOT/'worker_template.py';worker_hash=sha(worker_path)
    worker=import_path('_live_worker_learning_calls',worker_path)
    job=read(ROOT/'jobs/WARM_D4_JointIronSupervision_dev0.json')
    for path,key in [(ROOT/'data/dataset.npz','dataset_sha256'),(ROOT/'data/protocol.json','protocol_sha256'),
                     (ROOT/'data/parents_w07/dev0/predictions.npz','parent_prediction_sha256'),
                     (ROOT/'data/parents_w07/dev0/metadata.json','parent_metadata_sha256'),
                     (ROOT/'data/warm_experts/dev0/manifest.json','warm_manifest_sha256')]:
        assert sha(path)==job[key],('Changed data/prior',key)
    with np.load(ROOT/'data/dataset.npz',allow_pickle=False) as data:
        x,y,names=data['X'].astype(float),data['y'].astype(float),data['names'].tolist()
    with np.load(ROOT/'data/parents_w07/dev0/predictions.npz',allow_pickle=False) as data:
        indices={k:data[k].astype(int) for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')}
        parents={k:data[k].copy() for k in ('selection_train_oof','selection_valid_pred','train_oof','valid_pred')}
    warm=read(ROOT/'data/warm_experts/dev0/manifest.json')
    tr,va=indices['train_idx'],indices['valid_idx'];cases=[];observed=[];states={}
    with tempfile.TemporaryDirectory(prefix='bounded_smoke_',dir=HERE) as temporary:
        folder=Path(temporary)
        def capture(arm,final,selection=None):
            model=final['model'];path=folder/(arm+'.pt');model.save(path)
            data_path=folder/(arm+'.npz')
            np.savez_compressed(data_path,query_x=x[va],query_parent=parents['valid_pred'],
                fit_x=x[tr],fit_parent=parents['train_oof'],expected_query=final['prediction'],
                expected_fit=final['train_prediction'],expected_rate=model.rate_prediction(x[va]))
            cases.append(dict(arm=arm,model=path.name,inputs=data_path.name))
            rate_states={k:v.detach().clone() for k,v in model.rate.state_dict().items()}
            states[arm]=rate_states
            observed.append(dict(arm=arm,selection_settings=selection['selected_settings'] if selection else None,
                refit_settings=final['selected_settings'],selection_diagnostics=selection.get('diagnostics') if selection else None,
                final_diagnostics=final.get('diagnostics'),selection_curve=selection['curves'] if selection else None,
                refit_curve=final['curves'],model_sha256=sha(path),cold_inputs_sha256=sha(data_path),
                deployed_Iron_bitwise_parent=bool(np.array_equal(final['prediction'][:,0],parents['valid_pred'][:,0])),
                parent_Time_unused=final['selected_settings']['parent_Time_used'] is False))
        for arm in module.ARMS:
            config=dict(arm=arm,required_expert_count=13,rate_max_epochs=2,max_epochs=2)
            selection,final=worker.learning_calls(module,config,x,y,parents,names,indices,job['seed'],warm)
            assert 0<=selection['selected_settings']['epochs']<=2
            assert 0<=selection['selected_settings']['rate_epochs']<=2
            assert final['selected_settings']['epochs']==selection['selected_settings']['epochs']
            assert final['selected_settings']['rate_epochs']==selection['selected_settings']['rate_epochs']
            capture(arm,final,selection)
        # All solved arms have exactly the same independently selected rate.
        control=states['solved_rate_time_only']
        identical_rate=all(torch.equal(v,states[arm][k]) for arm in ('solved_rate_joint','solved_rate_guarded_joint')
                           for k,v in control.items())
        assert identical_rate
        c={**module.DEFAULTS,'arm':'solved_rate_time_only','rate_max_epochs':2,'max_epochs':2}
        settings={**c,'rate_epochs':0,'epochs':0,'rate_ready':False}
        stage=warm['refit'];config={**c,'warm_entries':stage['entries'],'fit_idx':tr.tolist(),'query_idx':va.tolist()}
        fallback=module.fit_predict(config,x[tr],y[tr],parents['train_oof'],x[va],parents['valid_pred'],names,
                                    job['seed'],selected_settings=settings)
        assert fallback['selected_settings']['epochs']==fallback['selected_settings']['rate_epochs']==0
        assert not fallback['selected_settings']['auxiliary_enabled']
        assert fallback['diagnostics']['initial_Time_gradient'] is None
        assert len(fallback['curves'])==2
        capture('explicit_epoch0_fallback',fallback)
        (folder/'cases.json').write_text(json.dumps(cases),'utf-8')
        environment=os.environ.copy();environment.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        completed=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--cold',str(folder)],
            cwd=HERE,env=environment,capture_output=True,text=True,timeout=45,check=True)
        cold=json.loads(completed.stdout)
        assert cold['status']=='PASS'
    for name,digest in freeze['source_files'].items():assert sha(HERE/name)==digest
    report=dict(status='PASS',time=datetime.now(timezone.utc).isoformat(),seconds=time.monotonic()-tick,
        fold='dev0',seed=job['seed'],source_directory=str(HERE),source_files=freeze['source_files'],
        source_hash=freeze['source_hash'],smoke_script_sha256=sha(Path(__file__)),
        worker_path=str(worker_path),worker_sha256=worker_hash,
        dataset_sha256=job['dataset_sha256'],protocol_sha256=job['protocol_sha256'],
        parent_prediction_sha256=job['parent_prediction_sha256'],parent_metadata_sha256=job['parent_metadata_sha256'],
        warm_manifest_sha256=job['warm_manifest_sha256'],torch_threads=torch.get_num_threads(),
        real_data_bounded_training=True,formal_daemon_started=False,limits=dict(rate_max_epochs=2,max_epochs=2),
        used_actual_worker_learning_calls=True,outer_query_labels_passed_to_fit_predict=False,
        worker_receives_dataset_but_slices_only_fit_and_internal_selection_targets=True,
        solved_arms_rate_weights_bitwise_identical=identical_rate,epoch0_fallback_legal=True,
        cold_load=cold,cases=observed,
        serialization_scope='Entire legal dev0 refit fit/query prediction arrays plus rate arrays were compared bitwise after loading a complete model in a fresh process, without dataset labels, warm manifests, source checkpoint paths or original model objects. Temporary smoke states removed. This is not full-data deployment training or organizer verification.',
        exact_controls=dict(E1_vs_E0='Same clamped-rate prelearning and frozen rate state; only product supervision on Time differs.',
            E2_vs_E1='Same pretrained frozen nuisance and joint loss; actual AdamW proposal direction guard differs.',
            E3_vs_E1='Constant-frozen epoch0 rate versus internally selected clamped-pretrained frozen rate; both use actual product gradients. Readiness gating can disable learned-rate auxiliary and must be inspected.',
            epoch0='No rate or Time fitting in explicit fallback; fitting-body and rate snapshots are lawful initial functions.'),
        source_modified=False,official_scores_used=False)
    (HERE/'LIVE_TRAINING_SMOKE.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8')
    print(json.dumps(dict(status=report['status'],seconds=report['seconds'],source_hash=report['source_hash'],
        epoch0_fallback_legal=True,solved_arms_rate_identical=identical_rate,
        cases=[dict(arm=v['arm'],epochs=v['refit_settings']['epochs'],rate_epochs=v['refit_settings']['rate_epochs'],
                    rate_ready=v['refit_settings']['rate_ready'],auxiliary_enabled=v['refit_settings']['auxiliary_enabled'],
                    guard_counts=v['final_diagnostics']['guard_counts']) for v in observed])))

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--cold':cold_verify(sys.argv[2])
    else:main()
