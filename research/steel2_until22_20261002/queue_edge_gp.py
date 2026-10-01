"""Freeze new modeling origins after two completed architecture batches."""
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,shutil,os
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.'+str(os.getpid())+'.partial')
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n','utf-8');os.replace(tmp,p)
def prepare():
    seen=[]
    for p in sorted((ROOT/'results').glob('*.json')):
        r=json.loads(p.read_text('utf-8'));curves=json.loads(Path(r['curves_path']).read_text('utf-8'))
        seen.append(dict(job_id=r['job_id'],experiment_id=r['experiment_id'],fold=r['fold'],result_sha256=sha(p),
            delta=r['score_delta_vs_same_local_parent'],metrics=r['metrics'],train_metrics=r['train_metrics'],
            epochs=r['selected_settings']['epochs'],representative_last_selection=curves['selection'][-1],
            same_checkpoint_steps=r['same_checkpoint_steps']))
    if not {f'E208_LocalQuadraticLAD__dev{i}' for i in range(3)}.issubset({r['job_id'] for r in seen}):raise ValueError('Await actual local-polynomial evidence')
    review=dict(time=datetime.now(timezone.utc).isoformat(),observed=seen,
        diagnosis=['Local Taylor and quadratic readouts improve their identical-neighborhood mean control but remain2+ points behind W07; stop this neighbor recipe.',
                   'TabM has a substantial same-origin ensemble benefit (~.4163 mean points) but all3 W07 comparisons are negative.',
                   'PC does not reliably improve shared ensemble at the deployed step: only1 of3 same-checkpoint K3 comparisons improves K0.',
                   'Next change the functional hypothesis: compositional learned edge curves versus additive control, and fit-only ARD Gaussian conditional functions with learned noise/shared-target covariance.'],
        source_of_next_mechanisms='Codex plus primary FastKAN/GP sources; not an assertion that these algorithms were never tried anywhere in history',
        official_scores_used=False,all_completed_new_runs_below_parent=True,reused_dev=True)
    save(ROOT/'REVIEW_02.json',review);save(ROOT/'reviewed_jobs.json',[r['job_id'] for r in seen])
    names=['experiment_worker.py','model_common.py','edge_function_models.py','gaussian_models.py']
    files={n:sha(ROOT/n) for n in names};digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    source=ROOT/'snapshots'/digest[:20];source.mkdir(parents=True,exist_ok=True)
    for n in names:
        p=source/n
        if p.exists() and sha(p)!=files[n]:raise ValueError('Frozen source changed')
        if not p.exists():shutil.copyfile(ROOT/n,p)
    arms=[
      ('E210_ComposedEdgeFunctions','edge_function_models.py',dict(composition=True,use_pc=False)),
      ('E211_ComposedEdgeJointPC','edge_function_models.py',dict(composition=True,use_pc=True)),
      ('E212_AdditiveEdgeControl','edge_function_models.py',dict(composition=False,use_pc=False)),
      ('E213_SharedARDGaussianProcess','gaussian_models.py',dict(shared_covariance=True)),
      ('E214_IndependentARDGaussianProcesses','gaussian_models.py',dict(shared_covariance=False))]
    # Scheduling recommendation uses only observed results; these new origins
    # receive protected budget. Their unknown outcomes are not fabricated.
    policy=json.loads((ROOT/'POLICY_STATE.json').read_text('utf-8')) if (ROOT/'POLICY_STATE.json').exists() else {}
    for a,(identity,module,config) in enumerate(arms):
        for f,fold in enumerate(('dev0','dev1','dev2')):
            parent=ROOT/'data/parents_w07'/fold;m=json.loads((parent/'metadata.json').read_text('utf-8'))
            job=dict(job_id=identity+'__'+fold,experiment_id=identity,module=module,config=config,root=str(ROOT),fold=fold,seed=261002,
                hypothesis=review['diagnosis'][-1],order=200+a*3+f,source_directory=str(source),source_files=files,source_hash=digest,
                dataset_sha256=sha(ROOT/'data/dataset.npz'),protocol_sha256=sha(ROOT/'data/protocol.json'),parent_recipe_hash=m['parent_recipe_hash'],
                parent_prediction_sha256=sha(parent/'predictions.npz'),parent_metadata_sha256=sha(parent/'metadata.json'),
                feedback_sha256=sha(ROOT/'REVIEW_02.json'),created_at=datetime.now(timezone.utc).isoformat(),
                exploration_policy=policy.get('selected_policy'),protected_unseen_structural_budget=True,
                claims_scope='LOCAL ONLY; repeated dev; new outcomes unknown',official_scores_used_for_fit_calibration_or_reward=False)
            p=ROOT/'jobs'/(job['job_id']+'.json')
            if p.exists():raise ValueError('No duplicate queue insertion')
            save(p,job)
    record=dict(jobs=15,mechanisms_and_controls=5,source_hash=digest,feedback_sha256=sha(ROOT/'REVIEW_02.json'),status='frozen')
    save(ROOT/'BATCH_03_PROPOSAL.json',record);print(json.dumps(record))
if __name__=='__main__':prepare()
