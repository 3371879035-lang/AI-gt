import pathlib,json,hashlib,ast
P=pathlib.Path(__file__).resolve().parent;H=P/'actual_engineering';H.mkdir(exist_ok=True)
prior=P.parent/'after_forest_cascade_feedback'
plan=json.loads((prior/'PROPOSAL.json').read_text('utf-8'))
plan.update(family='MODEL_DREAM_SUPERVISED_SYMBOLIC_TOPOLOGY',arms=['random_search','evolution'],budget=dict(worker_fits=4,candidate_fits_per_worker_max=384,candidate_fits_total_max=1536,irls_solves_total_max=18432,formal_authorized=False),approval_gate='reviews/SYMBOLIC_TOPOLOGY_SOURCE_ROOT_REVIEW.json',helper_status='Authored source only, execution rootgate required',history_scope='specific GMDH frozen function and completed privileged curves audit')
(P/'PROPOSAL.json').write_text(json.dumps(plan,indent=2),'utf-8')
s=(prior/'actual_engineering/run.py').read_text('utf-8').replace('PRIVILEGED_DISTILLATION_SOURCE_ROOT_REVIEW','SYMBOLIC_TOPOLOGY_SOURCE_ROOT_REVIEW').replace('zero_privilege','random_search').replace('observed_iron','evolution')
s=s.replace('0<=epochs<=80','0<=epochs<=24').replace("len(selected['curves'])!=81","len(selected['curves'])!=25")
start=s.index('    from sklearn.model_selection import KFold');end=s.index("    learned=selected['learned_model']",start)
s=s[:start]+"    for answer,rows in ((selected,a),(final,tr)):\n        expected=m.Prep(x[rows],list(names))\n        if expected.state()!=answer['model'].prep.state():raise ValueError('Fit-only prep rebuild')\n        if answer['diagnostics']['candidate_fits']!=16*(len(answer['curves'])-1):raise ValueError('Candidate budget path')\n"+s[end:]
s=s.replace("if learned is None or learned.student.n_estimators_!=80:","if learned is None or learned.candidate is None:")
s=s.replace("    if learned.student.n_features_in_!=learned.prep.transform(x[a]).shape[1]:raise ValueError('Student privileged feature leak')", "    if len(learned.candidate['coef'])!=learned.prep.transform(x[a]).shape[1]+5:raise ValueError('Symbolic readout width')")
s=s.replace("prep_refit=final['model'].prep.__dict__,prep_selection=selected['model'].prep.__dict__,learned_student_input_width=learned.student.n_features_in_", "prep_refit=final['model'].prep.state(),prep_selection=selected['model'].prep.state(),learned_readout_width=len(learned.candidate['coef']),learned_winner_AST_hash=learned.candidate['hash'],ownfit_target_center=final['model'].center,ownfit_target_scale=final['model'].scale")
s=s.replace("json_safe(final['model'].prep.__dict__)","final['model'].prep.state()").replace("json_safe(selected['model'].prep.__dict__)","selected['model'].prep.state()")
start=s.index('    summary.update(total_native_fits=');end=s.index('    gate()',start)
s=s[:start]+"    summary.update(total_candidate_fits=sum(v['candidate_fits'] for v in d),total_IRLS_solves=sum(v['irls_solves'] for v in d),learned_same_fresh_exact=True,learned_persistence_scope='Actual final24-generation champion; separate from selected origin',optimization_does_not_prove_generalization=True)\n    if summary['total_actual_epochs']>48 or summary['total_candidate_fits']>768 or summary['total_IRLS_solves']>9216:raise ValueError('Arm budget')\n"+s[end:]
ast.parse(s);(H/'run.py').write_text(s,'utf-8')
records=json.loads((P/'PRIVATE_HISTORY/AUDIT_RECORDS.json').read_text('utf-8'));curves={}
for item in records:
    if item['path'].endswith('CURVES.json') and 'after_forest_cascade_feedback' in item['path']:curves[pathlib.Path(item['path']).parent.name]=item['content']
z=curves['zero_privilege']['selection'];o=curves['observed_iron']['selection']
evidence=dict(status='READ_COMPLETED_FEEDBACK',selection_entries={k:len(v['selection']) for k,v in curves.items()},refit_entries={k:len(v['refit']) for k,v in curves.items()},treatment_wins_at_matched_prefix=sum(a['selection_time_mae_min']<b['selection_time_mae_min'] for a,b in zip(o[1:],z[1:])),prefixes=80,last5_inner_zero=[v['selection_time_mae_min'] for v in z[-5:]],last5_inner_privileged=[v['selection_time_mae_min'] for v in o[-5:]],not_convergence_proof=True,no_outer_score=True)
(P/'FEEDBACK_AUDIT.json').write_text(json.dumps(evidence,indent=2),'utf-8')
for f in P.rglob('*.py'):ast.parse(f.read_text('utf-8'))
manifest={str(f.relative_to(P)).replace('\\','/'):hashlib.sha256(f.read_bytes()).hexdigest() for f in P.rglob('*') if f.is_file() and f.name!='MANIFEST.json'}
(P/'MANIFEST.json').write_text(json.dumps({'status':'SOURCE_SYNTHETIC_ONLY_NO_REAL_FIT','files':manifest},indent=2),'utf-8');print(json.dumps({k:v for k,v in manifest.items() if k in ('main.py','actual_engineering/run.py','PROPOSAL.json','MODEL_DECISION.md','SYNTHETIC_REPORT.json')}))
