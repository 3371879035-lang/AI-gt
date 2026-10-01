"""Bind actual tensor-factor outcomes and failed positive-mechanism confirmation."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json
from controller import save
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def review():
    target=ROOT/'REVIEW_12.json'
    if target.exists():raise ValueError('Review is immutable')
    paths=sorted((ROOT/'results').glob('E25[01234]*.json'))
    if len(paths)!=15:raise ValueError('Read all actual structural and confirmation runs')
    observed=[];by={}
    for p in paths:
        v=json.loads(p.read_text('utf-8'));by[(v['experiment_id'][:4],v['fold'])]=v
        curve=Path(v['curves_path']);seq=json.loads(curve.read_text('utf-8'))['selection'];ep=v['selected_settings']['epochs']
        ix=sorted({0,len(seq)//2,len(seq)-1,next((i for i,q in enumerate(seq) if q.get('epoch')==ep),0)})
        observed.append(dict(job_id=v['job_id'],experiment_id=v['experiment_id'],fold=v['fold'],
          result_sha256=sha(p),curves_sha256=sha(curve),delta=v['score_delta_vs_same_local_parent'],
          metrics=v['metrics'],parent_metrics=v['parent_metrics'],train_metrics=v['train_metrics'],selection_metrics=v['selection_metrics'],
          settings=v['selected_settings'],representative_selection_curve=[seq[i] for i in ix],same_checkpoint_steps=v['same_checkpoint_steps']))
    controls=[]
    for fold in ('dev0','dev1','dev2'):
        old=json.loads((ROOT/'results'/('E235_WarmExpertSharpness__'+fold+'.json')).read_text('utf-8'))
        controls.append(dict(fold=fold,factorized_interactions_minus_additive=by[('E250',fold)]['metrics']['score']-by[('E251',fold)]['metrics']['score'],
          time_schema_minus_all_fields=by[('E250',fold)]['metrics']['score']-by[('E252',fold)]['metrics']['score'],
          warm_confirmation_parent_delta=by[('E254',fold)]['score_delta_vs_same_local_parent'],
          initial_warm_parent_delta=old['score_delta_vs_same_local_parent'],
          same_warm_manifest=old['warm_manifest_sha256']==by[('E254',fold)]['warm_manifest_sha256']))
    save(target,dict(time=datetime.now(timezone.utc).isoformat(),observed=observed,controls=controls,findings=[
      'All12 factor/additive structural runs remain below same-fold W07. Pair/triple factors beat the additive-only control by+1.400382/+1.350747/+1.688113 points. That is a genuine local mechanism gain over an underfitting control, not a champion gain.',
      'Declared Time schema beats all-field tensor representation on3/3 folds, +.377748/+.430841/+.334946 points. Dense inclusion of all fields worsens generalization even when fit score rises. This architectural-prior comparison does not prove any physical feature is irrelevant.',
      'Target-schema factor train96.76-96.96/query95.65-95.66 still indicates substantial variance. Later objective improvements worsen inner validation; residual factor training selects1/1/4 epochs and loses W07 on3/3. Do not sweep rank/order/seed of the same negative formula.',
      'Warm SAM new minibatch-order confirmation gives-.011363/+.002072/-.016770 points, despite earlier+.001803/+.000364/+.004461. Same fit-bound expert manifests are verified. Earlier tiny gains are unstable under this training-order change and are not a reliable candidate; do not cherry-pick the original seed as a robust result.'
    ],next_causal_change='Keep the useful low-dimensional interaction bias but replace learned finite CP factors with additive Gaussian-process covariance over smooth distinct-field interactions and explicit observation noise. Separate additive-only, all-field and monotone log-target-link controls. Marginal likelihood uses current fit labels only; no epoch or query-score optimization.',
      limitations=dict(LOCAL_ONLY=True,reused_development=True,no_untouched_confirm=True,official_scores_used=False,complete_paper_Dream_RSI_RRSI=False)))
    old=json.loads((ROOT/'reviewed_jobs.json').read_text('utf-8'));alljobs=sorted(set(old)|{v['job_id'] for v in observed})
    save(ROOT/'reviewed_jobs.json',alljobs)
    print(json.dumps(dict(reviewed=len(observed),total_reviewed=len(alljobs),controls=controls)))
if __name__=='__main__':review()
