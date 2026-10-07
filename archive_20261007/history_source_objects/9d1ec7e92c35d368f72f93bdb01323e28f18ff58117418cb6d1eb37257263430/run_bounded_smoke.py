"""Actual copied production worker, serial bounded calls. No controller/queue."""
import hashlib,json,pathlib,shutil,subprocess,time
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;ROOT=pathlib.Path(r'D:\AI+钢铁2\research\20261003_until11');PY=r'D:\python\python.exe'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text('utf-8-sig'))
def bound(p):return dict(path=str(p),sha256=sha(p))
start=time.perf_counter();local=HERE/'smoke_workspace';(local/'data/parents_w07/dev0').mkdir(parents=True,exist_ok=True)
for name in ['data/dataset.npz','data/protocol.json','data/parents_w07/dev0/metadata.json','data/parents_w07/dev0/predictions.npz']:
    p=local/name
    if p.exists():assert sha(p)==sha(ROOT/name)
    else:shutil.copyfile(ROOT/name,p)
worker=HERE/'worker_template.py'
if worker.exists():assert sha(worker)==sha(ROOT/'worker_template.py')
else:shutil.copyfile(ROOT/'worker_template.py',worker)
sources={p.name:sha(p) for p in [worker,HERE/'dataaware_median_mlp.py']}
sourcehash=hashlib.sha256(json.dumps(sources,sort_keys=True).encode()).hexdigest()
(HERE/'bounded_jobs').mkdir(exist_ok=True);records=[]
for arm,epochs in [('neutral',2),('dataaware',2),('neutral',0),('dataaware',0)]:
    jid=f'engineering_{arm}_epochs{epochs}_dev0';jp=HERE/'bounded_jobs'/f'{jid}.json'
    meta=read(local/'data/parents_w07/dev0/metadata.json')
    job=dict(job_id=jid,experiment_id=jid,root=str(local),fold='dev0',seed=260931,module='dataaware_median_mlp.py',
       source_directory=str(HERE),source_files=sources,source_hash=sourcehash,
       config=dict(initialization=arm,max_epochs=epochs),requires_warm_experts=False,
       dataset_sha256=sha(local/'data/dataset.npz'),protocol_sha256=sha(local/'data/protocol.json'),
       parent_recipe_hash=meta['parent_recipe_hash'],parent_prediction_sha256=sha(local/'data/parents_w07/dev0/predictions.npz'),
       parent_metadata_sha256=sha(local/'data/parents_w07/dev0/metadata.json'),engineering_only_not_frozen_or_enqueued=True)
    jp.write_text(json.dumps(job,ensure_ascii=False,indent=2)+'\n','utf-8')
    run=subprocess.run([PY,'-X','utf8','-B',str(worker),'--job',str(jp)],capture_output=True,text=True,encoding='utf-8',timeout=60)
    (HERE/'bounded_jobs'/f'{jid}.stdout.txt').write_text(run.stdout+'\n'+run.stderr,'utf-8')
    if run.returncode:raise RuntimeError(run.stdout+'\n'+run.stderr)
    cold=subprocess.run([PY,'-X','utf8','-B',str(HERE/'cold_load_probe.py'),'--job',str(jp)],capture_output=True,text=True,encoding='utf-8',timeout=60)
    if cold.returncode:raise RuntimeError(cold.stdout+'\n'+cold.stderr)
    rp=local/'results'/f'{jid}.json';r=read(rp);artifact=local/'artifacts'/jid;c=read(artifact/'curves.json');coldreport=read(artifact/'INDEPENDENT_COLD_LOAD.json')
    assert not c['outer_labels_used_for_selection'] and coldreport['status']=='PASS'
    assert len(c['selection'])==2*(epochs+1)
    settings=r['selected_settings'];assert max(settings['target_epochs'])<=epochs
    if epochs==0:assert settings['target_epochs']==[0,0] and len(c['refit'])==2
    active={}
    for target in ['Iron','Time']:
        updates=[q for q in c['selection'] if q['target']==target and q['epoch']>0]
        active[target]=dict(gradient_max_by_group={role:max([q['gradient_norm_by_group'][role] for q in updates],default=0.) for role in ['numeric_embedding','input_scale','ntp_weights','bias','activation']},
           selected_epoch=settings['target_epochs'][['Iron','Time'].index(target)],trained_epochs=epochs)
    records.append(dict(job=bound(jp),result=bound(rp),curves=bound(artifact/'curves.json'),model=bound(artifact/'model.pt'),
        independent_cold_load=bound(artifact/'INDEPENDENT_COLD_LOAD.json'),target_epochs=settings['target_epochs'],mechanism_activity=active,
        seconds=r['seconds'],engineering_scope='Actual worker selection/refit, positive output gate, same-process reload and separate-process bitwise serving. Outer metrics not used to choose recipe or claimed as full-budget research outcome.'))
    print(json.dumps(dict(job_id=jid,status='PASS',target_epochs=settings['target_epochs'],seconds=r['seconds']),ensure_ascii=False),flush=True)
report=dict(status='PASS',actual_worker=True,worker_copy_identical_to_root=True,worker_root_sha256=sha(ROOT/'worker_template.py'),
 source_hash=sourcehash,source_files=sources,script=bound(pathlib.Path(__file__)),cold_probe=bound(HERE/'cold_load_probe.py'),records=records,
 seconds=time.perf_counter()-start,CPU_threads=1,fold='dev0',selection_fit_rows=1100,inner_rows=276,refit_rows=1376,query_rows=689,
 positive_prediction_gate=True,independent_process_cold_load=True,epoch0_fallback_legal=True,
 formal_training=False,freeze_or_queue_or_daemon=False,full_budget_outcome_unknown=True,official_scores_used=False)
(HERE/'LIVE_TRAINING_SMOKE.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n','utf-8')
print(json.dumps(dict(status='PASS',seconds=report['seconds'],source_hash=sourcehash),ensure_ascii=False))
