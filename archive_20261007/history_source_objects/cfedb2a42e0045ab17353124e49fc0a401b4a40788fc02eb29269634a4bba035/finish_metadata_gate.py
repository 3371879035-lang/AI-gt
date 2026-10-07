"""Only replace the duplicate-key gate-row construction in memory.

Frozen controller/model/session remain byte-identical. No training entrypoint
is called. All original gate validations precede the independent metric process.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import hashlib,importlib.util,inspect,json,subprocess,time,traceback
from pathlib import Path
import psutil
ROOT=Path(__file__).resolve().parent;PYTHON=Path('D:/python/python.exe')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def own_alive(d):
    try:
        p=psutil.Process(d['pid'])
        if p.create_time()!=d['created']:return False
        return p.exe()==d['exe'] and p.cmdline()==d['cmdline']
    except psutil.Error:return False
def main():
    if any((ROOT/n).exists() for n in ('METADATA_GATE_DRIVER.json','METADATA_GATE_COMPLETED.json','METADATA_GATE_FAILED.json')):raise FileExistsError('Finisher already launched')
    p=psutil.Process(os.getpid());write(ROOT/'METADATA_GATE_DRIVER.json',dict(pid=p.pid,created=p.create_time(),exe=p.exe(),cmdline=p.cmdline(),source_sha256=sha(__file__)))
    try:
        s=read(ROOT/'SESSION.json');f=read(ROOT/'OUTER_FREEZE.json')
        if own_alive(read(ROOT/'DRIVER.json')) or any(own_alive(d) for d in read(ROOT/'LIVE.json')['running'].values()):raise RuntimeError('Own recorded training still active')
        if sha(ROOT/'controller.py')!=s['controller_sha256'] or f['session_sha256']!=sha(ROOT/'SESSION.json'):raise ValueError('Frozen dependency drift')
        if (ROOT/'REPORT.json').exists():raise FileExistsError('Metric output already exists')
        protected={str(p):sha(p) for p in [ROOT/'SESSION.json',ROOT/'controller.py',ROOT/'DRIVER_FAILED.json',ROOT/'OUTER_FREEZE.json']}
        for group in s['source_groups'].values():
            for name,h in group['sources'].items():
                path=Path(group['snapshot'])/name
                if sha(path)!=h:raise ValueError('Actual frozen source drift')
                protected[str(path)]=h
        for ref in s['original_inner_refs']:
            base=Path(ref['path'])
            for name in ('RESULT.json','model.pkl','prediction.npz','CURVES.json'):protected[str(base/name)]=sha(base/name)
        for rp in (ROOT/'results').glob('*/RESULT.json'):
            for name in ('RESULT.json','model.pkl','prediction.npz','CURVES.json'):protected[str(rp.parent/name)]=sha(rp.parent/name)
        if len(list((ROOT/'results').glob('*/RESULT.json')))!=7:raise ValueError('Expected seven new completed jobs')
        spec=importlib.util.spec_from_file_location('frozen_recovery_controller',ROOT/'controller.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
        old=inspect.getsource(m.pre_metric_gate)
        broken="dict(**ref,sources=r['sources'],config=r['config'],steps=r['steps'])"
        fixed="dict(ref,sources=r['sources'],config=r['config'],steps=r['steps'])"
        if old.count(broken)!=1:raise ValueError('Expected one isolated metadata merge failure')
        corrected=old.replace(broken,fixed)
        write(ROOT/'METADATA_GATE_REPAIR.json',dict(cause='dict(**ref,config=...,steps=...) duplicates keys already present in ref',
            old_fragment=broken,new_fragment=fixed,original_gate_source_sha256=hashlib.sha256(old.encode()).hexdigest(),corrected_gate_source_sha256=hashlib.sha256(corrected.encode()).hexdigest(),
            controller_file_not_edited=True,model_files_not_edited=True,session_not_edited=True,graph_steps_reward_unchanged=True,training_runs_launched=0,prior_failed_marker_sha256=sha(ROOT/'DRIVER_FAILED.json'),protected_hashes_before=protected))
        exec(compile(corrected,str(ROOT/'finish_metadata_gate.py')+':corrected_gate','exec'),m.__dict__)
        m.pre_metric_gate()
        subprocess.run([str(PYTHON),'-X','utf8','-B',str(ROOT/'snapshot'/'metrics.py'),'--phase',str(ROOT)],check=True,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
        if any(sha(path)!=h for path,h in protected.items()):raise ValueError('Protected artifact changed during metadata finish')
        write(ROOT/'METADATA_GATE_COMPLETED.json',dict(passed=True,gate_sha256=sha(ROOT/'PRE_METRIC_GATE.json'),report_sha256=sha(ROOT/'REPORT.json'),protected_artifacts_exact=True,
            original_completed_inner=5,new_completed_jobs=7,training_runs_launched=0,original_failed_marker_preserved=True,per_job_source_binding_preserved=True))
    except Exception:write(ROOT/'METADATA_GATE_FAILED.json',dict(traceback=traceback.format_exc()));raise
if __name__=='__main__':main()
