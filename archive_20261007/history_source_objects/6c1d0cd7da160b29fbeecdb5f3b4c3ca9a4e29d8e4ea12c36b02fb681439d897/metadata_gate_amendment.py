"""Read-only amendment for a policy-only label_space metadata insertion."""
import hashlib,json
from pathlib import Path
from adapter import configs

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'engineering_actual_gate'
def sha_bytes(b):return hashlib.sha256(b).hexdigest()
def sha(p):return sha_bytes(Path(p).read_bytes())
def main():
    old=json.loads((OUT/'ACTUAL_FIT_GATE.json').read_text(encoding='utf-8'))
    completed=json.loads((OUT/'ACTUAL_GATE_COMPLETED.json').read_text(encoding='utf-8'))
    if completed['aggregate_sha256']!=sha(OUT/'ACTUAL_FIT_GATE.json') or not old['passed'] or len(old['rows'])!=18:raise ValueError('Retained successful actual gate binding')
    code=(ROOT/'adapter.py').read_bytes()
    insertion=b"        label_space={'time':'residual_time','absolute_time':'absolute_time','dual':'absolute_dual'}[origin],\n"
    if code.count(insertion)!=1:raise ValueError('Exactly one declared metadata insertion')
    reconstructed=code.replace(insertion,b'',1)
    if sha_bytes(reconstructed)!=old['sources']['adapter.py']:raise ValueError('Actual adapter differs beyond metadata insertion')
    current=configs();seen=[]
    for row in old['rows']:
        config=next(c for c in current if c['id']==row['config']['id'])
        plain=dict(config);space=plain.pop('label_space')
        if plain!=row['config']:raise ValueError('Optimizer/graph/budget/seed/origin changed')
        expected={'time':'residual_time','absolute_time':'absolute_time','dual':'absolute_dual'}[config['origin']]
        if space!=expected:raise ValueError('Label role mapping')
        seen.append(dict(fold=row['fold'],id=config['id'],label_space=space,nonmetadata_config_exact=True))
    for name,h in old['sources'].items():
        if name!='adapter.py' and sha(ROOT/name)!=h:raise ValueError('Other gated source changed '+name)
    result=dict(schema='actual_gate_labelspace_metadata_only_amendment_v1',passed=True,
        original_actual_gate=str(OUT/'ACTUAL_FIT_GATE.json'),original_actual_gate_sha256=sha(OUT/'ACTUAL_FIT_GATE.json'),
        original_completed_sha256=sha(OUT/'ACTUAL_GATE_COMPLETED.json'),
        old_adapter_sha256=old['sources']['adapter.py'],new_adapter_sha256=sha(ROOT/'adapter.py'),
        removal_of_exact_declared_line_reconstructs_old_adapter_bytes=True,
        inserted_line=insertion.decode().rstrip('\n'),configs=seen,
        original_actual_18_optimization_evidence_unchanged=True,source_bindings={**old['sources'],'adapter.py':sha(ROOT/'adapter.py')},
        optimizer_updates_repeated=0,official_data_reopened=False,
        model_risk_episode_seed_learning_rate_or_budget_changed=False,
        reason='Expose truthful label-role metadata to policy grouping; no change to training mathematics.',
        future_resume_requires_final_source_and_config_binding=True,
        old_engineering_checkpoints_not_future_training_startpoints=True,
        amendment_source_sha256=sha(__file__))
    (OUT/'METADATA_GATE_AMENDMENT.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(passed=True,original_gate_sha256=result['original_actual_gate_sha256'],new_adapter_sha256=result['new_adapter_sha256'])))

if __name__=='__main__':main()
