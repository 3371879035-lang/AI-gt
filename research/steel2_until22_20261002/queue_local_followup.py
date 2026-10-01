"""Change the retrieval readout after inspecting actual learned-neighbor results."""
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,shutil,os
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.'+str(os.getpid())+'.partial')
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n','utf-8');os.replace(tmp,p)
def prepare():
    seen=[]
    for p in sorted((ROOT/'results').glob('*.json')):
        r=json.loads(p.read_text('utf-8'))
        curves=json.loads(Path(r['curves_path']).read_text('utf-8'))
        seen.append(dict(job_id=r['job_id'],result_sha256=sha(p),fold=r['fold'],experiment_id=r['experiment_id'],
            delta=r['score_delta_vs_same_local_parent'],train=r['train_metrics'],metrics=r['metrics'],epochs=r['selected_settings']['epochs'],
            representative_last_selection_curve=curves['selection'][-1]))
    required={'E204_LearnedNeighborhood__dev0','E204_LearnedNeighborhood__dev1','E204_LearnedNeighborhood__dev2'}
    if not required.issubset({r['job_id'] for r in seen}):raise ValueError('Actual deep-neighbor evidence not complete')
    review=dict(time=datetime.now(timezone.utc).isoformat(),observed=seen,
        diagnosis='Learned averaging improves strongly on fixed raw averaging but remains negative vs W07 across all3. TabM reduces single-MLP gap but is not competitive. OOF residual correction is not consistent and worsens as training proceeds. A local mean may have regression bias; inspect a local Taylor readout instead of only shrinking kernel temperature.',
        causal_status='Bias explanation is a hypothesis, not proven by outer results; synthetic affine control tests its intended capability.',
        next='Local LAD first-order / diagonal second-order polynomial with identical-neighborhood mean control.',official_scores_used=False,reused_dev=True)
    save(ROOT/'REVIEW_01.json',review)
    save(ROOT/'reviewed_jobs.json',[r['job_id'] for r in seen])
    names=['experiment_worker.py','local_polynomial.py'];files={n:sha(ROOT/n) for n in names}
    digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest();source=ROOT/'snapshots'/digest[:20];source.mkdir(parents=True,exist_ok=True)
    for n in names:
        target=source/n
        if target.exists() and sha(target)!=files[n]:raise ValueError('Frozen source mismatch')
        if not target.exists():shutil.copyfile(ROOT/n,target)
    arms=[('E207_LocalTaylorLAD',dict(order=1)),('E208_LocalQuadraticLAD',dict(order=2)),('E209_LocalMeanControl',dict(readout='mean'))]
    for a,(identity,config) in enumerate(arms):
        for f,fold in enumerate(('dev0','dev1','dev2')):
            parent=ROOT/'data/parents_w07'/fold;meta=json.loads((parent/'metadata.json').read_text('utf-8'))
            job=dict(job_id=identity+'__'+fold,experiment_id=identity,module='local_polynomial.py',config=config,
                hypothesis=review['next'],root=str(ROOT),fold=fold,seed=261002,order=100+a*3+f,source_directory=str(source),source_files=files,source_hash=digest,
                dataset_sha256=sha(ROOT/'data/dataset.npz'),protocol_sha256=sha(ROOT/'data/protocol.json'),parent_recipe_hash=meta['parent_recipe_hash'],
                parent_prediction_sha256=sha(parent/'predictions.npz'),parent_metadata_sha256=sha(parent/'metadata.json'),
                feedback_sha256=sha(ROOT/'REVIEW_01.json'),created_at=datetime.now(timezone.utc).isoformat(),
                claims_scope='LOCAL ONLY; architecture inspired; not exact DNNR; reused historical dev',official_scores_used_for_fit_calibration_or_reward=False)
            p=ROOT/'jobs'/(job['job_id']+'.json')
            if p.exists():raise ValueError('Do not duplicate existing followup')
            save(p,job)
    record=dict(jobs=9,mechanisms_and_controls=3,source_hash=digest,feedback_sha256=sha(ROOT/'REVIEW_01.json'),source_design_by='Codex after measured feedback')
    save(ROOT/'BATCH_02_PROPOSAL.json',record);print(json.dumps(record))
if __name__=='__main__':prepare()
