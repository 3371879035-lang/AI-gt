"""Audit local pairings, numerical replay, and ownership before publishing."""
from pathlib import Path
import json
import importlib.util
import psutil
import numpy as np

HERE=Path(__file__).resolve().parent;WORK=HERE.parent
s=importlib.util.spec_from_file_location('c',WORK/'feedback_dream_20260927/controller.py');c=importlib.util.module_from_spec(s);s.loader.exec_module(c)

def main():
    resources=[];identities=set()
    for name in ('smooth_feedback_r10','smooth_repair_r10b','logsmooth_feedback_r11'):
        path=WORK/'structural_dream_20260927_r05/runs'/name/'scheduler/STATE.json'
        state=c.read(path);assert state['counts']['pending']==state['counts']['running']==0
        if name!='smooth_feedback_r10':assert state['counts']['completed']==state['counts']['total']
        samples=[]
        for p in (path.parent/'resource_samples').glob('*.json'):samples.extend(c.read(p))
        for a in samples:
            for w in a['active']:
                identities.add((w['pid'],w['create_time']))
                identities.update((d['pid'],d['create_time']) for d in w.get('observed_descendants',[]))
        for r in c.read(path.parent/'RESULTS.json'):
            i=r['identity'];identities.add((i['pid'],i['create_time']))
        resources.append(dict(run=name,counts=state['counts'],state_sha256=c.sha(path),
            seconds=state['updated_at']-state['started_at'],max_workers=state['policy']['max_workers'],
            peak_workers=max(len(a['active']) for a in samples),minimum_available_gib=min(a['resources']['available_gib'] for a in samples)))
    for pid,created in identities:
        try:p=psutil.Process(pid)
        except psutil.NoSuchProcess:continue
        assert abs(p.create_time()-created)>.01,('Owned worker still running',pid)
    base=WORK/'structural_dream_20260927_r10_smooth';fixed=WORK/'structural_dream_20260927_r10b_smooth'
    repaired=[];failed=[]
    for fold in ('dev0','dev1','dev2'):
        for p in (base/'runs'/fold/'jobs').glob('*/result.json'):
            r=c.read(p);new=fixed/'runs'/fold/'jobs'/r['id']
            if r['status']=='failed':failed.append(dict(fold=fold,id=r['id'],error=r['error'],repaired_status=c.read(new/'result.json')['status']));continue
            with np.load(p.parent/'prediction.npz') as a,np.load(new/'prediction.npz') as b:
                np.testing.assert_array_equal(a['train'],b['train']);np.testing.assert_array_equal(a['valid'],b['valid'])
                repaired.append(dict(fold=fold,id=r['id'],max_prediction_difference=float(np.max(abs(a['raw']-b['raw'])))))
    c.write(HERE/'NUMERICAL_REPAIR_AUDIT.json',dict(original_failures=failed,completed_original_comparisons=repaired,
        note='Repaired version is the only scientific comparison table; original incomplete batch preserved, not counted as an independent replication.'))
    comparisons=[]
    for name in ('structural_dream_20260927_r10b_smooth','structural_dream_20260927_r11_logsmooth'):
        root=WORK/name;r=c.read(root/'POOLED_REVIEW.json')
        for row in r['rows']:assert abs(row['delta']-(row['metrics']['score']-r['reference']['score']))<1e-10
        gradient=[]
        for p in (root/'runs').glob('*/jobs/*/result.json'):
            m=c.read(p)['learner']
            if 'solver' not in m:continue
            gradient.extend(x['gradient_inf'] for x in m['inner_path']+[m['solver']])
        assert max(gradient)<=2e-7
        comparisons.append(dict(family=name,reference=r['reference']['score'],
            rows=[x for x in r['rows'] if x['id'].endswith('_two_seed')],max_gradient_inf=max(gradient)))
    c.write(HERE/'COMPARISON_AUDIT.json',dict(local_comparisons=comparisons,resources=resources,
        owned_processes_exited=True,confirmation_evaluated=False,official_score_used_in_deltas=False))
    contract=c.read(base/'PROTECTED_ARTIFACTS.json')
    assert c.sha(WORK.parent/'CURRENT_BEST.json')==contract['official']
    zipfile=WORK/'structural_dream_20260927_r04_submission/submission/求放过_AugmentedSparseJoint_322_submission.zip'
    assert c.sha(zipfile)==contract['zip']==c.sha(Path.home()/'Downloads'/zipfile.name)
    c.write(HERE/'PROTECTED_ARTIFACTS_VERIFIED.json',dict(official_pointer_unchanged=True,submission_zip_unchanged=True,
        official_ledger=c.read(WORK.parent/'CURRENT_BEST.json')['current_best']['score'],zip_sha256=c.sha(zipfile)))
    print(json.dumps(dict(resources=resources,original_failed=len(failed),comparisons_verified=True),indent=2))

if __name__=='__main__':main()
