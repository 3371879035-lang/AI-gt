"""Bind existing source/results/curves and owned source; stdlib only, no fits."""
from pathlib import Path
import json,hashlib,ast,datetime,urllib.request
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OLD=ROOT.parent/'20261003_until11'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,v):(HERE/name).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8')
paths=[ROOT/'reviews/CORRUPTION_ORIGIN_ROOT_ENGINEERING_RESULT_REVIEW.json',ROOT/'model_dream/after_hinge_broader_search/corruption_origin.py',ROOT/'model_dream/deepseek_learning_audit/REPORT.md',ROOT/'model_dream/deepseek_learning_audit/EVIDENCE_BINDINGS.json',ROOT/'CURRENT_STATE.json',OLD/'snapshots/43e69711021ca58d0cc6/tensor_anova.py',OLD/'snapshots/43e69711021ca58d0cc6/profiled_cp_lad.py',OLD/'snapshots/43e69711021ca58d0cc6/cross_transfer_cp.py',OLD/'reviews/B14_PROFILED_CP_ROOT_RESULT_REVIEW.json',OLD/'reviews/B15_CROSS_TRANSFER_ROOT_RESULT_REVIEW.json']
paths += [ROOT/'reviews'/n for n in ['ADAPTIVE_HINGE_ROOT_ENGINEERING_RESULT_REVIEW.json','LEAF_COMPETITION_ROOT_ENGINEERING_RESULT_REVIEW.json','SYMBOLIC_TOPOLOGY_ROOT_ENGINEERING_RESULT_REVIEW.json','HODGE_POTENTIAL_ROOT_ENGINEERING_RESULT_REVIEW.json','REGIME_RISK_ROOT_RESULT_REVIEW.json','SLICE_COVARIANCE_ROOT_RESULT_REVIEW.json']]
for arm in ('aligned','shuffled'):
    p=ROOT/'model_dream/after_hinge_broader_search/actual_engineering/REPORTS'/arm
    paths += [p/n for n in ('REPORT.json','selection_curves.json','refit_curves.json')]
cloud=Path(r'C:\Users\huani\Desktop\AI+钢铁云\02_研究工程\cloud_steel_high_upside_20261001')
paths += [cloud/'masked_representation'/n for n in ['pilot.py','REPORT.md','results.json','summary.json']]
paths += [cloud/'composed_spline_edges'/n for n in ['model.py','REPORT.md','reports/summary.json']]
bindings=[];diagnostics={}
for p in paths:
    if not p.is_file():raise FileNotFoundError(p)
    b=p.read_bytes();text=b.decode('utf-8-sig');bindings.append(dict(path=str(p),sha256=hashlib.sha256(b).hexdigest(),bytes=len(b)))
    if p.name in ('selection_curves.json','refit_curves.json'):
        d=json.loads(text);rows=d['curves'];pre=d['pretraining_curves'];values=[r.get('selection_time_mae_min') for r in rows];eligible=[(v,i) for i,v in enumerate(values) if v is not None]
        diagnostics[str(p)]=dict(curves_fully_parsed=len(rows),pretrain_fully_parsed=len(pre),first_fit_min=rows[0]['fit_time_mae_min'],last_fit_min=rows[-1]['fit_time_mae_min'],best_inner=min(eligible) if eligible else None,first_pretext=pre[0],last_pretext=pre[-1],global_convergence_proven=False)
    elif p.suffix=='.json':json.loads(text)
save('HISTORY_BINDINGS.json',dict(current_snapshot_only=True,not_all_history_novelty_proof=True,files=bindings,complete_VIME_curve_diagnostics=diagnostics,official_feedback_reward_used=False))
protocol=dict(status='SOURCE_ONLY_PENDING_ROOT_GATE',arms=['diagonal','transitions'],fold='dev0',seed=2026100301,worker='worker_template.learning_calls',config=dict(max_epochs=400,patience=80),representation=dict(rank=6,basis=8,fields=22,order='raw numeric schema then nominal spout',init='identical additive24IRLS fit-only origin; identical diagonal factors; offdiagonal/readoutzero',control='Offdiagonal masked exactzero',loss='deployed positive physicalTimeL1, normalized by fitTimeSD'),epochs=dict(stage0='additive origin eligible',stage1to400='joint fullTime updates',ownrefit='selected exact update count; rebuild origin/support/targetscale',parent_Time='reported comparator only; not training feature or anchor'),budgets=dict(engineering_fits=4,engineering_optimizer_epochs_max=1600,engineering_origin_solves=100,engineering_origin_IRLS_solves=96,engineering_origin_ridge_initializations=4,seconds_per_fit_max=1800,formal_authorized=False,future_formal_budget_if_separately_reviewed=dict(fits=8,optimizer_epochs_max=3200,origin_solves=200,origin_IRLS_solves=192,origin_ridge_initializations=8)),selection='natural inner physicalTimeMAE; strict improvement then80 stale',units=dict(Iron='t',Time='min'),query_boundary='outeryNaN; selective tr labels; no queryX support/pretrain/calibration/weights; prediction uses only frozen fit state',resources=dict(native_threads=1,logical_cores=22,core_cap=20,reserved_cores=2,preimport_gib=5.9,runtime_reserve_gib=5,parallel_admission=dict(idle_min=4,ram_gib_min=7.5),perstart_idle_min=3,max_arm_workers=2),evidence=['full origin+selection/refit curves','ownfit support and target statistics','initial state/origin match','active transition and blocked control','all-domain floors/supportclip/core saturation/matrix rowsums','selected/refit/finallearned same+fresh cold','targetfree served finite differences','source/input hashes before+after','sameclock compared separately selectedclocks','no candidate merely from control win'])
save('PROTOCOL.json',protocol)
inputs=['worker_template.py','data/dataset.npz','data/protocol.json','data/parents_w07/dev0/predictions.npz','data/parents_w07/dev0/metadata.json','service_objective/teacher_adapter.py']
proposal=dict(family='MODEL_DREAM_FUNCTION_TRAIN_CHANNEL_TRANSITIONS',status='SOURCE_ONLY_ROOT_GATE_REQUIRED',module='main.py',requires_warm_experts=False,benefit_established=False,actual_training_started=False,author_full_reproduction=False,scope='one paired dev0 selection→ownrefit internal engineering',input_bindings={n:sha(ROOT/n) for n in inputs},parent_recipe_hash='345de1c6df289a45cb5db7737a37c28a8c114b97ffa41a7534e4db3f074872e2',approval_gate='reviews/FUNCTION_TRAIN_SOURCE_ROOT_REVIEW.json',protocol=protocol,primary_urls=['https://arxiv.org/abs/1801.00885','https://github.com/goroda/Compressed-Continuous-Computation/blob/master/pyexamples/c3py_regress_example.py'],history_summary='Oldpair/tripleCP differs from allorder diagonal control; full adds cross-channel paths. VIME/cloud reconstruction negatives motivate directtarget supervision. No global category-novelty claim.')
save('PROPOSAL.json',proposal)
source={};assertions=[]
for p in sorted(p for p in HERE.rglob('*.py') if 'previous_snapshot' not in p.parts):
    tree=ast.parse(p.read_text('utf-8'));source[p.relative_to(HERE).as_posix()]=sha(p);assertions.append(dict(path=str(p),ast_parse=True))
helper=(HERE/'actual_engineering/run.py').read_text('utf-8')
for token in ['worker.learning_calls','selective_targets','np.isnan(y[va]).all()','initial>=7.5 and idle>=4','idle<3','now<5','initial<5.9','maximum_optimizer_epochs=1600','core_cap=20','native_threads=1','bind(False)']:
    if token not in helper:raise AssertionError('Static source contract '+token)
save('STATIC_ENGINEERING_REPORT.json',dict(status='STATIC_ONLY_PASS_NO_HELPER_IMPORT',AST=assertions,helper_sha256=sha(HERE/'actual_engineering/run.py'),source_helper_executed=False,actual_fit=False))
manifest={p.relative_to(HERE).as_posix():sha(p) for p in sorted(HERE.rglob('*')) if p.is_file() and p.name!='MANIFEST.json'}
save('MANIFEST.json',dict(files=manifest,source_files=source,created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),real_training_started=False))
print(json.dumps(dict(status='BOUND_SOURCE_ONLY',source_sha256=sha(HERE/'main.py'),helper_sha256=sha(HERE/'actual_engineering/run.py'),history_files=len(bindings),own_files=len(manifest))))
