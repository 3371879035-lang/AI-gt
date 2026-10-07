"""Change expert training supervision, keeping verified fit-local initial bodies."""
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,shutil,os
ROOT=Path(__file__).resolve().parent;HISTORY=ROOT.parent/'20261002_structural_reset'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.partial');tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n','utf-8');os.replace(tmp,p)
def copy(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists() and sha(src)!=sha(dst):raise ValueError('Verified immutable input changed')
    if not dst.exists():shutil.copyfile(src,dst)
def prepare():
    rows=[]
    for p in sorted((ROOT/'results').glob('*.json')):
        r=json.loads(p.read_text('utf-8'));curve=json.loads(Path(r['curves_path']).read_text('utf-8'))
        rows.append(dict(job_id=r['job_id'],experiment_id=r['experiment_id'],fold=r['fold'],result_sha256=sha(p),
            delta=r['score_delta_vs_same_local_parent'],metrics=r['metrics'],parent=r['parent_metrics'],train=r['train_metrics'],
            last_selection_curve=curve['selection'][-1]))
    if len(rows)!=42:raise ValueError('Review the actual completed new batches first')
    review=dict(time=datetime.now(timezone.utc).isoformat(),observed=rows,official_scores_used=False,
        diagnosis=['All42 new independent/control runs are behind W07, including both targets separately; no component gain is hidden by the other target.',
                   'PC improves composed edge model over same-origin control on all3 folds, but the representation remains far behind W07; do not simply deepen it.',
                   'Warm E101 compared pooled mean-prediction loss. Its selection did not include the recorded zero-epoch parent as a selectable checkpoint; fix that protocol issue rather than use it to reject warm learning.',
                   'TabM independent-member supervision reduced the cold MLP gap. Transfer that learning mechanism to actual13 fit-local canonical expert bodies; contrast individual and bootstrap member supervision against corrected pooled control.'],
        next='Change per-expert supervised objective, not seed/lr or official-score extrapolation.',
        limitations='Only13 of the19 W07 members are the transferable canonical pool; other parent components remain fixed. This is not all seven canonical T2 networks or all19 members training together.',reused_dev=True)
    save(ROOT/'REVIEW_03.json',review);save(ROOT/'reviewed_jobs.json',[r['job_id'] for r in rows])
    old=HISTORY/'data/warm_experts';new=ROOT/'data/warm_experts'
    for fold in ('dev0','dev1','dev2'):
        manifest=json.loads((old/fold/'manifest.json').read_text('utf-8'))
        for stage in ('selection','refit'):
            for entry in manifest[stage]['entries']:
                for kind in ('checkpoint','metadata','source'):
                    src=Path(entry[kind+'_path']);dest=new/src.relative_to(old)
                    copy(src,dest);entry[kind+'_path']=str(dest)
        save(new/fold/'manifest.json',manifest)
    original=(HISTORY/'joint_experts.py').read_text('utf-8')
    original=original.replace("mechanism = {'freeze_bodies': bool(config.get('freeze_bodies', False)), 'experts': len(entries)}",
        "mechanism = {'freeze_bodies': bool(config.get('freeze_bodies', False)), 'experts': len(entries), 'objective': config.get('objective','pooled')}")
    original=original.replace("best, best_state, best_epoch = float('inf'), None, 0",
        "best = curves[0]['selection_time_mae'] if selection_y is not None else float('inf')\n    best_state = copy.deepcopy(model.network.state_dict()) if selection_y is not None else None\n    best_epoch = 0\n    bag = torch.tensor(rng.random((len(x),len(entries))) < .8, dtype=torch.float64)\n    if mechanism['objective'] != 'pooled':\n        for parameter in model.network.coupling.parameters(): parameter.requires_grad_(False)")
    oldloss='loss = abs(predicted - truth[ids]).mean() / model.loss_scale'
    newloss="""if mechanism['objective']=='pooled':
                loss = abs(predicted - truth[ids]).mean() / model.loss_scale
            else:
                values=model.network.values([a[ids] for a in inputs]).double()
                mask=bag[ids] if mechanism['objective']=='bootstrap_members' else torch.ones_like(values)
                loss=member_absolute_loss(values,truth[ids],mask)/model.loss_scale"""
    if original.count(oldloss)!=1:raise ValueError('Unexpected objective source')
    original=original.replace(oldloss,newloss)
    original+='\n\ndef member_absolute_loss(values,truth,mask):\n    return (((values-truth[:,None]).abs()*mask).sum(0)/mask.sum(0).clamp_min(1)).mean()\n'
    (ROOT/'member_objective.py').write_text(original,'utf-8')
    worker=(HISTORY/'experiment_worker.py').read_text('utf-8').replace("if job['module']=='joint_experts.py':","if job.get('requires_warm_experts') or job['module']=='joint_experts.py':")
    # Existing running source snapshots stay unchanged; new jobs use this new one.
    (ROOT/'warm_worker_template.py').write_text(worker,'utf-8')
    names={'experiment_worker.py':ROOT/'warm_worker_template.py','member_objective.py':ROOT/'member_objective.py'}
    files={name:sha(p) for name,p in names.items()};digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    source=ROOT/'snapshots'/digest[:20];source.mkdir(parents=True,exist_ok=True)
    for name,p in names.items():copy(p,source/name)
    arms=[('E215_IndividualExpertSupervision','members'),('E216_BootstrapExpertSupervision','bootstrap_members'),('E217_CorrectedPooledControl','pooled')]
    for a,(identity,objective) in enumerate(arms):
        for f,fold in enumerate(('dev0','dev1','dev2')):
            parent=ROOT/'data/parents_w07'/fold;m=json.loads((parent/'metadata.json').read_text('utf-8'))
            job=dict(job_id=identity+'__'+fold,experiment_id=identity,module='member_objective.py',config=dict(objective=objective,max_epochs=80,learning_rate=.0003),
                hypothesis=review['next'],requires_warm_experts=True,warm_manifest_sha256=sha(new/fold/'manifest.json'),
                root=str(ROOT),fold=fold,seed=261002,order=300+a*3+f,source_directory=str(source),source_files=files,source_hash=digest,
                dataset_sha256=sha(ROOT/'data/dataset.npz'),protocol_sha256=sha(ROOT/'data/protocol.json'),parent_recipe_hash=m['parent_recipe_hash'],
                parent_prediction_sha256=sha(parent/'predictions.npz'),parent_metadata_sha256=sha(parent/'metadata.json'),
                feedback_sha256=sha(ROOT/'REVIEW_03.json'),created_at=datetime.now(timezone.utc).isoformat(),
                claims_scope='LOCAL ONLY; verified own fit-local bodies; actual13 of19 W07 pool',official_scores_used_for_fit_calibration_or_reward=False)
            p=ROOT/'jobs'/(job['job_id']+'.json')
            if p.exists():raise ValueError('Duplicate warm objective queue')
            save(p,job)
    record=dict(jobs=9,mechanisms_and_controls=3,source_hash=digest,feedback_sha256=sha(ROOT/'REVIEW_03.json'),zero_epoch_selection_fixed=True)
    save(ROOT/'BATCH_04_PROPOSAL.json',record);print(json.dumps(record))
if __name__=='__main__':prepare()
