from pathlib import Path
import hashlib,json,importlib.util,subprocess,tarfile
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'projection'
SPEC=importlib.util.spec_from_file_location('own_remote',ROOT.parents[1]/'gpu_breakthrough_20261003/remote.py')
remote=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(remote)
REMOTE='/home/ubuntu/ai_gt_gpu_20261003/training_diagnostics_20261004_v1/projection'
PY='/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    assert not OUT.exists(),'Do not duplicate a recorded projection'
    decision_path=ROOT.parent/'diagnosis_actor_v1/dispatch.json';d=json.loads(decision_path.read_text(encoding='utf8'))
    assert d['action']=='ADMIT_BOUNDED_SAVED_PROJECTION_DIAGNOSTIC' and d['next_updates']==0 and d['projection_count']==6
    assert sha(d['decision_path'])==d['decision_sha256']
    for r in d['feedback']:assert sha(r['path'])==r['sha256']
    OUT.mkdir();source=ROOT/'projection_worker.py'
    freeze={'schema':'saved_projection_diagnosis_v1','source_file':'projection_worker.py','source_sha256':sha(source),
        'original_source_contract_sha256':sha(ROOT.parent/'gpu_concept_probe/CONTRACT.json'),
        'actor_dispatch_path':str(decision_path),'actor_dispatch_sha256':sha(decision_path),
        'actor_decision_sha256':d['decision_sha256'],'arms':['P','C','J'],'source_step':500,
        'kinds':['global','spout'],'coefficient_estimation':'unweighted arithmetic mean over all FIT / same spout FIT theta(h)',
        'initial_projection_abs_tolerance':1e-10,'optimizer_updates':0,'projection_count':6,'wall_time_cap_seconds':120,
        'selection':'fixed diagnosis only; all6 evaluated together after complete gate, no deployment selection',
        'query_truth_uploaded':False}
    (OUT/'FREEZE.json').write_text(json.dumps(freeze,indent=2),encoding='utf8')
    remote.run(PY+' -','from pathlib import Path\np=Path('+repr(REMOTE)+')\nassert not p.exists()\np.mkdir()\n')
    remote.upload(source,REMOTE+'/projection_worker.py');remote.upload(OUT/'FREEZE.json',REMOTE+'/FREEZE.json')
    (OUT/'LOCAL_LAUNCH.json').write_text(json.dumps({'freeze_sha256':sha(OUT/'FREEZE.json'),'remote':REMOTE,'actor_consumed':True}),encoding='utf8')
    remote.run('timeout 120s '+PY+' -X utf8 -B '+REMOTE+'/projection_worker.py',timeout=140)
    remote.run(PY+' -','''from pathlib import Path
import tarfile,json,hashlib
p=Path(REMOTE)
r=json.loads((p/'COMPLETED.json').read_text());assert r['pass']
names=['COMPLETED.json','DRIVER.json','FREEZE.json','COEFFICIENTS.pt']+[x['prediction_file'] for x in r['rows']]
with tarfile.open(p/'results.tar.gz','w:gz') as t:
 for n in names:t.add(p/n,arcname=n)
print(json.dumps({'completed':True,'projection_count':r['projection_count'],'seconds':r['seconds']}))
'''.replace('REMOTE',repr(REMOTE)))
    subprocess.run(['scp',*remote.SSH_OPTIONS,remote.HOST+':'+REMOTE+'/results.tar.gz',str(OUT/'results.tar.gz')],check=True)
    original_freeze=sha(OUT/'FREEZE.json')
    with tarfile.open(OUT/'results.tar.gz') as t:
        for m in t.getmembers():assert m.isfile() and len(Path(m.name).parts)==1 and not m.name.startswith('/')
        t.extractall(OUT)
    assert sha(OUT/'FREEZE.json')==original_freeze
    print(json.dumps({'directory':str(OUT),'completed_sha256':sha(OUT/'COMPLETED.json')}))
if __name__=='__main__':main()
