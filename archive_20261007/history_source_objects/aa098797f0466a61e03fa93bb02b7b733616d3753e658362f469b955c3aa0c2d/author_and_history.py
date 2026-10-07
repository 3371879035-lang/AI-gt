"""Primary public architecture and frozen completed reports only; no data/model loads."""
import ast,hashlib,json,pathlib,urllib.request
H=pathlib.Path(__file__).resolve().parent;R=H.parents[1];O=H.parent/'after_cubic_depth_feedback'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n','utf-8')
def get(url):
    with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'local-source-audit'}),timeout=30) as v:return v.read()
commit=json.loads(get('https://api.github.com/repos/cemanil/LNets/commits/master'))['sha'];sources=[]
for rel in ['lnets/models/activations/group_sort.py','lnets/models/layers/dense/bjorck_linear.py','lnets/utils/math/projections/__init__.py','lnets/utils/math/projections/l2_ball.py','lnets/utils/math/projections/project.py','README.md']:
    raw=get('https://raw.githubusercontent.com/cemanil/LNets/'+commit+'/'+rel);sources.append(dict(path=rel,sha256=hashlib.sha256(raw).hexdigest(),text=raw.decode('utf-8')))
write(H/'PRIVATE_HISTORY/AUTHOR_SOURCE.json',dict(commit=commit,sources=sources))
write(H/'PRIMARY_SOURCE_RECEIPT.json',dict(repo='https://github.com/cemanil/LNets',commit=commit,paper='https://proceedings.mlr.press/v97/anil19a.html',sources=[{k:v for k,v in a.items() if k!='text'} for a in sources],scope='Architecture only; independent projected spectral-ball GroupSort regression, not author Bjorck orthonormalization reproduction. No data/weights/dependencies.'))
paths=[R/'reviews/ADAPTIVE_KNOT_DEPTH_ROOT_ENGINEERING_RESULT_REVIEW.json',R/'reviews/ADAPTIVE_KNOT_DEPTH_COMPLETE_COMPACT_CURVES.json',O/'main.py',O/'actual_engineering/COMPACT.json']
paths += [O/'actual_engineering/PRIVATE'/arm/n for arm in ('uniform_transport','adaptive_transport') for n in ('CURVES.json','REPORT.json')]
paths += [R/'model_dream/after_p6_feedback/contractive_depth.py',R/'model_dream/after_p8_feedback/sobolev_component.py',R/'model_execution/implicit_transfer.py',R/'reviews/CONTRACTIVE_DEPTH_ROOT_RESULT_REVIEW.json',R/'reviews/SOBOLEV_COMPONENT_ROOT_ENGINEERING_RESULT_REVIEW.json',R/'reviews/MODEL_DREAM_D1_ENGINEERING_FAMILY_ROOT_REVIEW.json']
past=pathlib.Path(r'D:\AI+钢铁2\research\20261002_until22')
paths += [past/'tangent_specialization.py',past/'snapshots/74012a16a2866c52da99/tangent_specialization.py']
paths += [past/'results'/f'{arm}__dev{fold}.json' for arm in ('E357_TangentSpecialized_MLP','E358_TangentMLP_TaskOnly') for fold in (0,1)]
paths += [past/'artifacts'/f'{arm}__dev{fold}'/'curves.json' for arm in ('E357_TangentSpecialized_MLP','E358_TangentMLP_TaskOnly') for fold in (0,1)]
binding=[];records=[]
for p in paths:
    if not p.exists():
        if 'COMPACT_CURVES' in p.name:
            matches=list((R/'reviews').glob('ADAPTIVE*KNOT*CURVE*.json'));assert len(matches)==1;p=matches[0]
        else:raise FileNotFoundError(p)
    text=p.read_text('utf-8-sig');obj=json.loads(text) if p.suffix=='.json' else text
    if p.suffix=='.py':ast.parse(text)
    binding.append(dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size));records.append(dict(path=str(p),content=obj))
write(H/'PRIVATE_HISTORY/COMPLETE_READ.json',records);write(H/'HISTORY_BINDINGS.json',dict(scope='Specific completed graphs; no global novelty or exhausted-family claim',files=binding))
audit={}
for arm in ('uniform_transport','adaptive_transport'):
    c=json.loads((O/'actual_engineering/PRIVATE'/arm/'CURVES.json').read_text('utf-8'));sel=c['selection'];rep=json.loads((O/'actual_engineering/PRIVATE'/arm/'REPORT.json').read_text('utf-8'))
    learn=sel[1:];audit[arm]=dict(selection_rows=len(sel),refit_rows=len(c['refit']),parent=sel[0]['selection_time_mae_min'],best=min(learn,key=lambda a:a['selection_time_mae_min']),last=learn[-1],last200_fit_change=learn[-1]['fit_time_mae_min']-learn[-200]['fit_time_mae_min'],last200_inner_change=learn[-1]['selection_time_mae_min']-learn[-200]['selection_time_mae_min'],transport_jumps=[v['fit_Time_jump_MAE_min'] for v in rep['selection_diagnostics']['knot_transport_trace']])
write(H/'FEEDBACK_AUDIT.json',dict(actual=audit,diagnosis='Capacity actually fits hard labels while inner deteriorates; shared122row prefix exact in rootreview. Input sensitivity was not measured by these curves, so sensitivity remains hypothesis.',current_recipe_stopped=True,convergence_proved=False,novelty='End-to-end operator-norm constrained GroupSort graph versus same graph unconstrained. P8 recurrent h contraction leaves encoder/readout unconstrained. TANGOS penalizes sampled latent Jacobians and cosines, not a whole-function hard bound. P11 matches13teacher Jacobians, not a sensitivity bound. D1 profiles teacher heads/body; not this graph.',pending_B_FTT_and_C_Bayesian_not_evaluated=True))
print('Read source/completed feedback and fetched architecture only: '+commit)
