"""Record the 18 actual clamped/free results before choosing a new mechanism."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json
from controller import save
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def review():
    target=ROOT/'REVIEW_11.json'
    if target.exists():raise ValueError('Review is immutable')
    paths=sorted((ROOT/'results').glob('E24[456789]*.json'))
    if len(paths)!=18:raise ValueError('Read all six configurations across three folds')
    observed=[];by={}
    for p in paths:
        v=json.loads(p.read_text('utf-8'));by[(v['experiment_id'][:4],v['fold'])]=v
        curve=Path(v['curves_path']);seq=json.loads(curve.read_text('utf-8'))['selection'];ep=v['selected_settings']['epochs']
        ix=sorted({0,len(seq)//2,len(seq)-1,next((i for i,q in enumerate(seq) if q.get('epoch')==ep),0)})
        observed.append(dict(job_id=v['job_id'],experiment_id=v['experiment_id'],fold=v['fold'],
          result_sha256=sha(p),curves_sha256=sha(curve),delta=v['score_delta_vs_same_local_parent'],
          metrics=v['metrics'],parent_metrics=v['parent_metrics'],train_metrics=v['train_metrics'],
          selection_metrics=v['selection_metrics'],settings=v['selected_settings'],
          representative_selection_curve=[seq[i] for i in ix],same_checkpoint_steps=v['same_checkpoint_steps']))
    controls=[]
    for fold in ('dev0','dev1','dev2'):
        controls.append(dict(fold=fold,field_clamped_minus_free=by[('E244',fold)]['metrics']['score']-by[('E245',fold)]['metrics']['score'],
          mlp_clamped_minus_free=by[('E246',fold)]['metrics']['score']-by[('E247',fold)]['metrics']['score'],
          warm_clamped_minus_free=by[('E248',fold)]['metrics']['score']-by[('E249',fold)]['metrics']['score']))
    findings=[
      'All12 direct predictors remain below matched local W07. Field clamped training beats free control on2/3 folds, as does independent MLP clamped training, but this is only a mechanism comparison. Direct train96.32-96.93/query95.45-95.70 is a large generalization gap.',
      'Correct-fit-label clamped energy declines and wrong-pair energy separates on the direct origins. Nevertheless K3 only improves K0 on2/3 clamped folds and mixed free folds; energy discrimination is insufficient evidence of a useful conditional target predictor.',
      'Warm hidden corrections select epochs0/0/1 (clamped) and0/0/2 (free). Most are exactly the parent. Clamped dev2 is-.000160 points and free dev2+.000196, both tiny. Later training loss falls while inner selection worsens. Do not tune phase weight/K/seed on this failed correction recipe.',
      'All13 fit-bound W07 hidden bodies are frozen and auditable; their existing prediction structure generalizes better than these unrestricted new heads. Flattening thousands of hidden coordinates and regressing small residuals has not established new signal.',
      'Warm SAM E235 remains a separate tiny positive on3/3 folds, with same-recipe control improvement+.000158/+.000364/+.000521. It merits a different training-order confirmation, not a claim of a new official champion.'
    ]
    save(target,dict(time=datetime.now(timezone.utc).isoformat(),observed=observed,controls=controls,findings=findings,
      next_causal_change='Replace dense field mixing and decoder-agreement objectives with target-specific smooth univariate effects and shared low-rank distinct-field tensor interactions. Compare additive-only, all-field and matching OOF-residual controls. Separately confirm the previously positive warm SAM mechanism with new minibatch order.',
      limitations=dict(LOCAL_ONLY=True,reused_development=True,no_untouched_confirm=True,official_scores_used=False,complete_paper_Dream_RSI_RRSI=False)))
    old=json.loads((ROOT/'reviewed_jobs.json').read_text('utf-8'))
    save(ROOT/'reviewed_jobs.json',sorted(set(old)|{v['job_id'] for v in observed}))
    print(json.dumps(dict(reviewed=len(observed),total_reviewed=len(set(old)|{v['job_id'] for v in observed}),controls=controls)))
if __name__=='__main__':review()
