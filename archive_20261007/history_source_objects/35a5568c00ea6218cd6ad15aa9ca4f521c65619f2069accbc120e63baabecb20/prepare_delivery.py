"""Stdlib-only evidence and helper authoring; never imports scientific/data code."""
import ast,hashlib,json,pathlib
H=pathlib.Path(__file__).resolve().parent;R=H.parents[1];OLD=H.parent/'after_symbolic_topology_feedback'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n','utf-8')
main=H/'main.py';s=main.read_text('utf-8')
s=s.replace("layer.knots.copy_(newknots);layer.coef.copy_(coef)","if not bool(torch.isfinite(coef).all() and torch.isfinite(error).all()):raise FloatingPointError('Finite transport')\n    layer.knots.copy_(newknots);layer.coef.copy_(coef)")
s=s.replace("loss.backward()","\n                if not bool(torch.isfinite(loss)):raise FloatingPointError('Finite learning loss')\n                loss.backward()")
s=s.replace("grad.append(total_grad);optimizer.step()","\n                if not np.isfinite(total_grad):raise FloatingPointError('Finite gradient')\n                grad.append(total_grad);optimizer.step()")
ast.parse(s);main.write_text(s,'utf-8')
paths=[R/'reviews'/n for n in ('CUBIC_EDGE_FUNCTION_ROOT_ENGINEERING_RESULT_REVIEW.json','CUBIC_EDGE_COMPLETE_COMPACT_CURVES.json','CUBIC_EDGE_POSTFIT_DOMAIN_DIAGNOSTIC.json')]
paths += [OLD/'actual_engineering'/'PRIVATE'/arm/n for arm in ('zero_edges','learned_edges') for n in ('CURVES.json','REPORT.json')]
paths += [OLD/'main.py',R/'model_dream/deepseek_learning_audit/REPORT.md']
C=pathlib.Path(r'C:\Users\huani\Desktop\AI+钢铁云\02_研究工程\cloud_steel_high_upside_20261001\composed_spline_edges')
paths += list(C.rglob('*.py'))+list(C.rglob('*.json'))
CP=pathlib.Path(r'D:\AI+钢铁2\research\20261003_until11\line_mechanism\interaction_depth\profiled_cp')
paths += [CP/'profiled_cp_lad.py',CP/'bounded_lad.py',OLD/'PRIVATE_HISTORY/AUTHOR_SOURCE.json',OLD/'PRIMARY_SOURCE_RECEIPT.json']
bindings=[];private=[]
for p in paths:
    text=p.read_text('utf-8-sig');obj=json.loads(text) if p.suffix=='.json' else text
    bindings.append(dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size));private.append(dict(path=str(p),content=obj))
write(H/'PRIVATE_HISTORY/READ_EVIDENCE.json',private)
write(H/'HISTORY_BINDINGS.json',dict(scope='Specific frozen graphs and complete current curves; not universal exhaustion',files=bindings,private_evidence='PRIVATE_HISTORY/READ_EVIDENCE.json'))
audit={}
for arm in ('zero_edges','learned_edges'):
    curves=json.loads((OLD/'actual_engineering/PRIVATE'/arm/'CURVES.json').read_text('utf-8'))
    rows=curves['selection'];learn=[v for v in rows if v['epoch']>0]
    audit[arm]=dict(selection_rows=len(rows),refit_rows=len(curves['refit']),parent_inner_min=rows[0]['selection_time_mae_min'],best_learned=min(learn,key=lambda v:v['selection_time_mae_min']),last=learn[-1],last20_fit_change=learn[-1]['fit_time_mae_min']-learn[-20]['fit_time_mae_min'],last20_inner_change=learn[-1]['selection_time_mae_min']-learn[-20]['selection_time_mae_min'])
write(H/'FEEDBACK_AUDIT.json',dict(actual=audit,convergence_established=False,cloud_KAN_already_exists=True,cloud_grid='Fit min/max input and initialized latent knots once; no training-time redistribution in frozen model.py',prior_profiled_CP='Actual optimal LAD dual/envelope and acceptance reoptimization already present; variable projection rejected as new claim',root_cause='Density allocation is unresolved hypothesis; finite partition and no clipping do not establish inadequate knot support',decision='Same learned graph with paired dynamic fit-only knots, deep common clock; neither receipt optimization nor claimed gain'))
p=json.loads((OLD/'PROPOSAL.json').read_text('utf-8'))
p.update(family='MODEL_DREAM_ADAPTIVE_KNOT_DEPTH',arms=['uniform_transport','adaptive_transport'],approval_gate='reviews/ADAPTIVE_KNOT_DEPTH_SOURCE_ROOT_REVIEW.json',history_scope='Frozen local/cloud composed KAN, profiled CP and primary author grid relocation; see bindings',mechanism='Fit-only quantile knot relocation with label-free approximate edge-function transport')
p['budget']=dict(worker_fits=4,learned_model_initializations_max=4,optimizer_updates_per_fit_max=1600,optimizer_updates_total_max=6400,knot_events_per_fit_max=8,knot_events_total_max=32,formal_authorized=False)
p['clock']=dict(common_warm_updates=120,relocation_updates=list(range(121,1601,200)),maximum_epoch=1601,selection_stop='Fit-only empirical stationarity after480 updates,200window fit range/MAD-free relative <=.0005 and preclip gradient mean<=.001',own_refit_stop='Selected epoch exact prefix, ownfit rebuilt; no empirical early stop')
p['control']='Identical learned architecture and clock; uniform identity transport and spline optimizer moment reset at same events'
write(H/'PROPOSAL.json',p)
helper=(OLD/'actual_engineering/run.py').read_text('utf-8').replace('CUBIC_EDGE_FUNCTION_SOURCE_ROOT_REVIEW','ADAPTIVE_KNOT_DEPTH_SOURCE_ROOT_REVIEW').replace('zero_edges','uniform_transport').replace('learned_edges','adaptive_transport')
helper=helper.replace("if not 0<=epochs<=121 or len(final['curves'])!=epochs+1 or len(selected['curves'])!=122:raise ValueError('Budget')","if not 0<=epochs<=1601 or len(final['curves'])!=epochs+1 or not 2<=len(selected['curves'])<=1602:raise ValueError('Budget')")
helper=helper.replace("    if arm=='uniform_transport' and float(learned.net.first.coef.norm())!=0.:raise ValueError('Frozenzero spline changed')\n",'')
helper=helper.replace('Actual final121 checkpoint; separate from selected origin','Actual terminal deep checkpoint; separate from selected origin')
helper=helper.replace("summary['total_actual_epochs']>242 or summary['total_optimizer_updates']>240","summary['total_actual_epochs']>3202 or summary['total_optimizer_updates']>3200")
helper=helper.replace("    gate()\n    write(HERE/(arm+'_COMPACT.json'),summary)","    summary.update(knot_events=sum(len(v['knot_transport_trace']) for v in d),selection_stationarity=selected['diagnostics']['empirical_stationarity_reached'],selection_cap_exhausted=selected['diagnostics']['cap_exhausted'],convergence_proved=False)\n    if summary['knot_events']>16:raise ValueError('Transport event cap')\n    gate()\n    write(HERE/(arm+'_COMPACT.json'),summary)")
helper=helper.replace("    if selected['curves'][0]", "    write(p/'CURVES.json',dict(selection=selected['curves'],refit=final['curves']))\n    write(p/'DIAGNOSTICS.json',dict(selection=selected['diagnostics'],refit=final['diagnostics']))\n    if selected['curves'][0]")
ast.parse(helper);(H/'actual_engineering').mkdir(exist_ok=True);(H/'actual_engineering/run.py').write_text(helper,'utf-8')
print('Authored source/helper and read-only evidence; no scientific imports, no actual fits')
