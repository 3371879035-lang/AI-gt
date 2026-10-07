import hashlib,json
from pathlib import Path
from datetime import datetime
import mpmath,numpy
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def main():
    s=read(ROOT/'SESSION.json');jobs=[]
    for ref in s['original_inner_refs']:jobs.append(dict(id=ref['id'],stage='inner',action='reuse_existing_no_retraining',source_group='original',original_artifact_path=ref['path'],result_sha256=ref['result_sha256']))
    jobs.append(dict(id=s['missing_inner'],stage='inner',action='only_missing_training',source_group='repaired',original_failed_evidence_preserved=True))
    for fold in s['plans']:
        for cfg in s['grammar']:
            group='original' if cfg['id']=='RFR_absolute' else 'repaired'
            jobs.append(dict(id=f'outer_{cfg["id"]}_{fold}',stage='outer',action='label_blind_refit_after_all_inner_complete',source_group=group,own_inner_frozen_depth_only=True))
    write(ROOT/'SOURCE_MAP.json',dict(session_sha256=sha(ROOT/'SESSION.json'),source_groups=s['source_groups'],jobs=jobs,original_completed_jobs_retrained=0))
    write(ROOT/'RECOVERY_PLAN.json',dict(created=datetime.now().astimezone().isoformat(),cause='Original convex head stationarity 1.216809144713561e-8 above unchanged1e-8; implementation failure, not model effect failure.',
       repair='60-digit same-objective gradient/objective/Armijo accumulation with float64 SPD Hessian proposals; only original stationarity or Armijo failure triggers it. Rounded output must pass original stationarity<=1e-8, and high-precision stationarity<=1e-10.',
       unchanged=['risk smooth_absolute','delta0.01','ridge0.0001','seed20261003','width64','random_features128','maximum64layers','real-ID roles','FIT-only targets','own-inner checkpoint selection','oldSESSION and snapshot','all five completed RESULT/model/pred/CURVES/log artifacts'],
       tests=dict(mathematical=read(ROOT/'TESTS.json')['check_count'],protocol=read(ROOT/'PROTOCOL_TESTS.json')['count']),source_map_sha256=sha(ROOT/'SOURCE_MAP.json'),
       no_new_long_training_started_by_subagent=True,original_invalid_failure_not_scientific_negative=True,
       runtime=dict(mpmath=mpmath.__version__,numpy=numpy.__version__,longdouble_eps=float(numpy.finfo(numpy.longdouble).eps)),
       original_protected_evidence=s['prior_failure_evidence'],limits=['Development folds reused','Shared representation not end-to-end honest','Source changes recorded per job; no pretend uniform source','No external data/weights or GPU','No leaderboard-derived fit/reward']))
    write(ROOT/'READY.json',dict(prepared=True,not_started_by_subagent=True,preserved_inner=5,only_missing_inner=1,blind_refits=6,max_workers=1,
       controller_sha256=s['controller_sha256'],session_sha256=sha(ROOT/'SESSION.json'),source_map_sha256=sha(ROOT/'SOURCE_MAP.json'),
       launch=[str(Path('D:/python/python.exe')),'-X','utf8','-B',str(ROOT/'controller.py'),'run'],CPU_start_at_most=92,free_RAM_start_at_least_GiB=3,
       original_completed_jobs_retrained=0))
    print(json.dumps(read(ROOT/'READY.json'),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
