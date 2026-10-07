import json,hashlib
from pathlib import Path
from datetime import datetime,timezone
r=Path(__file__).resolve().parent
observed=[]
for p in sorted((r/'results').glob('E23[345678]*.json')):
 v=json.loads(p.read_text('utf-8')); cp=Path(v['curves_path']); seq=json.loads(cp.read_text('utf-8'))['selection']; ep=v['selected_settings']['epochs']
 ix=sorted({0,len(seq)//2,len(seq)-1,next((i for i,q in enumerate(seq) if q['epoch']==ep),0)})
 observed.append(dict(job_id=v['job_id'],experiment_id=v['experiment_id'],fold=v['fold'],result_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),curves_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),delta=v['score_delta_vs_same_local_parent'],metrics=v['metrics'],parent_metrics=v['parent_metrics'],train_metrics=v['train_metrics'],selection_metrics=v['selection_metrics'],settings=v['selected_settings'],representative_selection_curve=[seq[i] for i in ix]))
warm=[]; sharp=[]
for f in ('dev0','dev1','dev2'):
 read=lambda e:json.loads(next((r/'results').glob(e+'__'+f+'.json')).read_text('utf-8'))
 a,b=read('E233_DirectFieldAttentionSAM'),read('E234_DirectFieldAttentionAdamControl');sharp.append(dict(fold=f,sam_minus_adam=a['metrics']['score']-b['metrics']['score']))
 a,b=read('E235_WarmExpertSharpness'),read('E217_CorrectedPooledControl');warm.append(dict(fold=f,sam_minus_pooled=a['metrics']['score']-b['metrics']['score'],parent_delta=a['score_delta_vs_same_local_parent'],matched_manifests=a['warm_manifest_sha256']==b['warm_manifest_sha256']))
review=dict(time=datetime.now(timezone.utc).isoformat(),observed=observed,matched_sharpness_control=sharp,matched_warm_control=warm,
 findings=['Direct-field SAM beats Adam on dev0 but loses dev1/dev2; every direct outcome remains substantially below matching W07. SAM alone is not a general fix for this backbone.',
 'Warm SAM improves W07 by +0.001803/+0.000364/+0.004461 and historical pooled control by about +0.000158/+0.000364/+0.000521. This is a tiny local positive, not a structural breakthrough or new official score. Retain as an unconfirmed refinement.',
 'Warm early epochs 1/16/11 selected; later fit loss falls while selection Time error grows. Do not extend the same failed late-epoch recipe or run a radius/seed sweep.',
 'Evidence-selected interactions beat additive posterior control, but direct train scores94.58-94.72 and query93.71-94.15 still indicate insufficient representation; fit evidence maximization is not competition loss minimization.',
 'OOF residual ARD loses all3 folds (-.035032/-.069661/-.059434). Pruning polynomial coefficients alone does not expose reliable conditional residual structure.'],
 next_causal_change='Replace global polynomial and affine-token representation with fit-trained sparse oblique oblivious partitions. Compare learned versus fixed routing; Attention reads interaction-partition tokens instead of isolated raw-field tokens. Joint latent-and-target predictive coding and a legal OOF-residual origin provide independent mechanism controls, not hyperparameter rotations.',
 limitations=dict(LOCAL_ONLY=True,reused_development=True,no_untouched_confirm=True,official_scores_used=False,complete_paper_Dream_RSI_RRSI=False))
p=r/'REVIEW_09.json'
if p.exists():raise ValueError('Immutable review already exists')
p.write_text(json.dumps(review,ensure_ascii=False,indent=2)+'\n','utf-8')
old=json.loads((r/'reviewed_jobs.json').read_text('utf-8'));new=sorted(set(old+[v['job_id'] for v in observed]))
(r/'reviewed_jobs.json').write_text(json.dumps(new,indent=2)+'\n','utf-8')
print(json.dumps(dict(observed=len(observed),reviewed=len(new),sharpness=sharp,warm=warm)))
