import pathlib,json,hashlib,ast
P=pathlib.Path(__file__).resolve().parent;H=P/'actual_engineering';H.mkdir(exist_ok=True);prior=P.parent/'after_privileged_distillation_feedback';ROOT=P.parents[1]
plan=json.loads((prior/'PROPOSAL.json').read_text('utf-8'));plan.update(family='MODEL_DREAM_CUBIC_EDGE_FUNCTIONS',arms=['zero_edges','learned_edges'],budget=dict(worker_fits=4,learned_model_initializations_max=4,optimizer_updates_total_max=480,formal_authorized=False),approval_gate='reviews/CUBIC_EDGE_FUNCTION_SOURCE_ROOT_REVIEW.json',helper_status='Authored source only, execution requires rootgate',history_scope='specific symbolic/GMDH/hinge/Bernstein/contractive-depth function audit')
(P/'PROPOSAL.json').write_text(json.dumps(plan,indent=2),'utf-8')
s=(prior/'actual_engineering/run.py').read_text('utf-8').replace('SYMBOLIC_TOPOLOGY_SOURCE_ROOT_REVIEW','CUBIC_EDGE_FUNCTION_SOURCE_ROOT_REVIEW').replace('random_search','zero_edges').replace('evolution','learned_edges')
s=s.replace('0<=epochs<=24','0<=epochs<=121').replace("len(selected['curves'])!=25","len(selected['curves'])!=122")
s=s.replace("if answer['diagnostics']['candidate_fits']!=16*(len(answer['curves'])-1):raise ValueError('Candidate budget path')", "if answer['diagnostics']['optimizer_updates']!=max(len(answer['curves'])-2,0):raise ValueError('Optimizer budget path')")
s=s.replace("if learned is None or learned.candidate is None:","if learned is None or learned.net is None:")
s=s.replace("if len(learned.candidate['coef'])!=learned.prep.transform(x[a]).shape[1]+5:raise ValueError('Symbolic readout width')", "if learned.net.first.base.shape[0]!=learned.prep.transform(x[a]).shape[1]:raise ValueError('Raw edge input width')\n    if arm=='zero_edges' and float(learned.net.first.coef.norm())!=0.:raise ValueError('Frozenzero spline changed')")
s=s.replace("learned_readout_width=len(learned.candidate['coef']),learned_winner_AST_hash=learned.candidate['hash']", "learned_edge_input_width=int(learned.net.first.base.shape[0]),learned_first_spline_norm=float(learned.net.first.coef.detach().norm())")
start=s.index('    summary.update(total_candidate_fits=');end=s.index('    gate()',start)
s=s[:start]+"    summary.update(total_optimizer_updates=sum(v['optimizer_updates'] for v in d),learned_model_initializations=sum(v['learned_models_initialized'] for v in d),learned_same_fresh_exact=True,learned_persistence_scope='Actual final121 checkpoint; separate from selected origin',optimization_does_not_prove_generalization=True)\n    if summary['total_actual_epochs']>242 or summary['total_optimizer_updates']>240 or summary['learned_model_initializations']>2:raise ValueError('Arm budget')\n"+s[end:]
ast.parse(s);(H/'run.py').write_text(s,'utf-8')
hist=P/'PRIVATE_HISTORY/HISTORY.json';records=json.loads(hist.read_text('utf-8'));extra=[ROOT/'model_dream/parallel_third_open/bernstein_iron.py',ROOT/'model_dream/after_leaf_competition_feedback/adaptive_hinge.py',ROOT/'model_dream/after_p6_feedback/contractive_depth.py',ROOT/'reviews/BERNSTEIN_IRON_ROOT_RESULT_REVIEW.json',ROOT/'reviews/ADAPTIVE_HINGE_ROOT_ENGINEERING_RESULT_REVIEW.json']
for f in extra:
    text=f.read_text('utf-8-sig');obj=json.loads(text) if f.suffix=='.json' else text
    if f.suffix=='.py':ast.parse(text)
    records.append(dict(path=str(f),sha256=hashlib.sha256(f.read_bytes()).hexdigest(),bytes_read=len(f.read_bytes()),content=obj))
hist.write_text(json.dumps(records,ensure_ascii=False,indent=2),'utf-8');(P/'HISTORY_BINDINGS.json').write_text(json.dumps([{k:v for k,v in r.items() if k!='content'} for r in records],ensure_ascii=False,indent=2),'utf-8')
curves={}
for item in records:
    if item['path'].endswith('CURVES.json') and 'after_privileged_distillation_feedback' in item['path']:curves[pathlib.Path(item['path']).parent.name]=item['content']
a,b=curves['random_search']['selection'],curves['evolution']['selection']
counts={}
for item in records:
    if item['path'].endswith('REPORT.json'):
        d=item['content']['selection_diagnostics'];key=pathlib.Path(item['path']).parent.name;counts[key]={}
        for generation in d['supervised_lineage_trace']:
            for q in generation['candidate_lineage']:counts[key][q['operator']]=counts[key].get(q['operator'],0)+1
evidence=dict(status='READ_COMPLETED_FEEDBACK',selection_entries={k:len(v['selection']) for k,v in curves.items()},refit_entries={k:len(v['refit']) for k,v in curves.items()},first_generation_equal=a[1]==b[1],lineage_counts=counts,final_inner_random=a[-1]['selection_time_mae_min'],final_inner_evolution=b[-1]['selection_time_mae_min'],generation7_random=a[7]['selection_time_mae_min'],generation7_evolution=b[7]['selection_time_mae_min'],exact_LAD_or_convergence_claim=False,all_symbolic_failure_claim=False,no_outer_score=True)
(P/'FEEDBACK_AUDIT.json').write_text(json.dumps(evidence,indent=2),'utf-8')
for f in P.rglob('*.py'):ast.parse(f.read_text('utf-8'))
files={str(f.relative_to(P)).replace('\\','/'):hashlib.sha256(f.read_bytes()).hexdigest() for f in P.rglob('*') if f.is_file() and f.name!='MANIFEST.json'}
(P/'MANIFEST.json').write_text(json.dumps({'status':'SOURCE_SYNTHETIC_ONLY_NO_REAL_FIT','files':files},indent=2),'utf-8');print(json.dumps({k:v for k,v in files.items() if k in ('main.py','actual_engineering/run.py','PROPOSAL.json','MODEL_DECISION.md','SYNTHETIC_REPORT.json')}))
