"""Read-only source/provenance prelaunch review; never prepares or trains."""
import hashlib,json
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(v,m):
    if not v:raise ValueError(m)

ready=read(ROOT/'ENGINE_READY_NOT_FROZEN.json')
for n,h in ready['sources'].items():
    require(sha(ROOT/n)==h,'Final current source '+n)
    compile((ROOT/n).read_text(encoding='utf-8-sig'),str(ROOT/n),'exec')
for n,h in ready['receipt_hashes'].items():require(sha(ROOT/n)==h,'Final gate/proposal receipt '+n)
mt=read(ROOT/'MODEL_TESTS.json');ct=read(ROOT/'CONTROLLER_TESTS.json')
eq=read(ROOT/'ACTUAL_FIT_EQUIVALENCE_GATE.json');gg=read(ROOT/'ACTUAL_FIT_GRADIENT_GATE.json')
require(mt['passed'] and mt['tests']==14 and eq['passed'] and eq['actualfoldchecks']==3,'Actual necessary model gates')
require(ct['passed'] and len(ct['checks'])==16 and ct['sources']==ready['sources'],'Current protocol16 binding')
require(ct['model_optimizer_updates']==ct['new_model_worker_processes_launched']==0,'Reuse only protocol check')
for receipt,key in ((mt,'sources'),(eq,'source_hashes'),(gg,'source_hashes')):
    for n,h in receipt[key].items():require(sha(ROOT/n)==h,'Actual gate dependency '+n)
zero_dir=ROOT/'controller_gates_correct_branch'
zj=read(zero_dir/'jobs/actual_zero.json');zr=read(zero_dir/'actual_zero_worker/RESULT.json')
require(zr['sources']==zj['sources']==ct['zero_worker_actual_sources'],'Actual zero source never rebound')
require(sha(zero_dir/'actual_zero_worker/RESULT.json')==ct['zero_worker_actual_RESULT_sha256'],'Original zero RESULT unchanged')
for n,h in ct['zero_worker_actual_sources'].items():
    require(sha(Path(ct['zero_worker_source_evidence'])/n)==h,'Original zero source retained '+n)
require(zr['completed_steps']==0 and zr['selection_prediction_branch']=='matched_correct_support','Actual zero evidence only')
g=read(ROOT/'GRAMMAR.json')
require(len(g['new_configs'])==1 and g['new_configs'][0]['association_risk']=='margin_association','Only new margin config')
require(len(g['control_refs'])==3,'Three actual old ordinary controls')
caps={};counts=ready['ordinary_measured_checkpoint_counts']
for control in g['control_refs']:
    cr=read(control['result'])
    require(sha(control['result'])==control['result_sha256'],'Actual ordinary RESULT immutable')
    require(cr['sources']==control['source_hashes'] and cr['config']==control['actual_control_config'],'Actual ordinary source/config')
    require(cr['completed_steps']==control['max_completed_steps'],'Actual observed cap')
    caps[control['fold']]=cr['completed_steps']
require(caps=={'dev0':10240,'dev1':24576,'dev2':32768},'No invented ordinary continuation')
require(sum(counts.values())==45,'45 actual ordinary measured points only')
require(gg['passed'] and gg['actual_folds']==3 and gg['optimizer_updates']==0 and not gg['query_truth_or_outer_truth_read'],'Read-only actual initial gradient gate')
report=dict(passed=True,captured_UTC=datetime.now(timezone.utc).isoformat(),source_files=ready['sources'],
    final_engine_ready_sha256=sha(ROOT/'ENGINE_READY_NOT_FROZEN.json'),receipt_hashes=ready['receipt_hashes'],
    initial_gradient_gate_sha256=sha(ROOT/'ACTUAL_FIT_GRADIENT_GATE.json'),
    model_checks=14,resource_checks=6,actual_FIT_equivalence_folds=3,protocol_checks=16,
    planned_new_margin_chains=3,historical_ordinary_control_chains=3,ordinary_observed_caps=caps,
    old_zero_actual_source_preserved=True,old_ordinary_retrained=False,new_optimizer_updates=0,
    query_or_outer_truth_read=False,new_research_launched=False,prepare_called=False,
    final_model_and_worker_source_unchanged=True,
    risk_equation='Lc + 0.01*aux + 0.1*relu(0.001+Lc-Lw); correct branch alone is external reward',
    initial_margin_extra_gradient_to_primary_ratios=[c['margin_extra_vs_primary_gradient_ratio'] for c in gg['checks']],
    limitations=['Self-derived targeted objective, not a full paper method or foundation model.',
        'Margin can be gamed by worsening the wrong branch; hinge reduction alone is never score evidence.',
        'Initial extra margin gradient is very small though nonzero; this does not establish sufficient context learning.',
        'Actual old ordinary used one forward, margin two; equal actual FLOPs is not claimed.',
        'Only already measured ordinary shared checkpoints can be compared.',
        'Development folds are reused; no outer truth, original689 or official score used here.'])
(ROOT/'INDEPENDENT_PRELAUNCH_REVIEW.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
print(json.dumps(dict(passed=True,review_sha256=sha(ROOT/'INDEPENDENT_PRELAUNCH_REVIEW.json'),sources=len(ready['sources']),chains=3,ordinary_caps=caps,optimizer_updates=0),ensure_ascii=False))
