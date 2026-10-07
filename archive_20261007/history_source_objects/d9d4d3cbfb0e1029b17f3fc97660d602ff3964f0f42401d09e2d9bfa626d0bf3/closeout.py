"""Verify the completed bounded runs and preserve the existing submission."""
from pathlib import Path
import datetime
import hashlib
import json
import psutil

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]

def read(path):return json.loads(path.read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    paths=[HERE/'runs/first_batch/scheduler/STATE.json',HERE/'runs/exact_backbone/scheduler/STATE.json',
        ROOT/'work/structural_dream_20260927_r06_confirm/runs/confirmation/scheduler/STATE.json']
    assert all(read(p)['status']=='completed' and read(p)['counts']['running']==0 for p in paths)
    assert sum(read(p)['counts']['completed'] for p in paths)==84
    for path in paths:
        records=read(path.parent/'RESULTS.json')
        for record in records:
            ident=record['identity']
            try:proc=psutil.Process(ident['pid'])
            except psutil.NoSuchProcess:continue
            assert abs(proc.create_time()-ident['create_time'])>.01, ('Owned process still alive',ident)
    best=read(ROOT/'CURRENT_BEST.json');assert best['current_best']['score']==96.5067
    submitted=Path(r'C:\Users\huani\Downloads\求放过_AugmentedSparseJoint_322_submission.zip')
    assert sha(submitted)=='f67cc35e95f2aabe3849ab828d592b7bccd6ffac67b91ee63c5f7ccb9e4b4805'
    start=read(ROOT/'work/structural_dream_20260927_r05_interaction/runs/dev0/PROTOCOL.json')['inputs']['CURRENT_BEST.json']
    assert sha(ROOT/'CURRENT_BEST.json')==start
    evidence=[HERE/'ROUND_REVIEW.json',ROOT/'work/structural_dream_20260927_r06_exact/POOLED_REVIEW.json',
              ROOT/'work/structural_dream_20260927_r06_confirm/POOLED_REVIEW.json']
    out=dict(as_of=datetime.datetime.now(datetime.timezone.utc).isoformat(),official_best=96.5067,
        official_pointer_unchanged=True,new_submission_generated=False,retained_unscored_candidate='AugmentedSparseJoint_322',
        retained_zip_sha256=sha(submitted),retained_candidate_historical_confirmation=96.51912839701427,
        new_exact_main_candidate_historical_confirmation=96.49937191751039,actual_jobs=84,new_mechanisms=5,
        no_automatic_upload=True,no_new_automation=True,all_owned_workers_idle=True,
        decision='Keep the prior ZIP for now; no tested replacement showed better supporting evidence. Do not claim search exhausted or local score guaranteed online.',
        completed_states={str(p.relative_to(ROOT)):sha(p) for p in paths},
        evidence={str(p.relative_to(ROOT)):sha(p) for p in evidence})
    (HERE/'FINAL_DECISION.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:out[k] for k in ['actual_jobs','new_mechanisms','official_pointer_unchanged','all_owned_workers_idle','new_submission_generated']}))

if __name__=='__main__':main()
