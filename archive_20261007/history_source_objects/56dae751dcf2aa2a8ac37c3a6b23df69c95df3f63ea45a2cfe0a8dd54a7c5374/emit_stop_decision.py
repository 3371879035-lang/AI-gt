"""Read actual completed metadata and dry-consume a STOP; no native runtime."""
import copy
import datetime
import hashlib
import json
import sys
from pathlib import Path, PurePosixPath

BASE = Path(r'D:\AI+钢铁\research\gpu_next_structure_scout_20261003\feature_contrastive_v1')
RUN = BASE / 'controller_v1/runtime_research_d13b0266d6154b1c8ba590b6c1661970'
OUT = BASE / 'production_v1/decision_review_6000_v1'
FREEZE = BASE / 'production_v1/scientific_freeze_v1'
REMOTE = PurePosixPath('/home/ubuntu/ai_gt_gpu_20261003/feature_contrastive_v1_research_v1')
sys.path.insert(0, str(BASE / 'controller_v1'))
from control_schema import digest, file_sha, require
from stage_controller import StageController

def read(path, expected=None):
    if expected:
        require(file_sha(path) == expected, 'Bound input hash changed: '+str(path))
    return json.loads(path.read_text(encoding='utf-8'))

def emit(name, value):
    p = OUT / name
    require(not p.exists(), 'Never overwrite prior decision evidence')
    with p.open('x', encoding='utf-8', newline='\n') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
    return {'path':str(p), 'sha256':file_sha(p)}

class LocalReadController(StageController):
    def _artifact(self, ref):
        raw = ref['path']
        if raw.startswith('/'):
            rel = PurePosixPath(raw).relative_to(REMOTE)
            p = RUN / 'mirror' / Path(*rel.parts)
        else:
            p = Path(raw)
        p = p.resolve()
        require(p.is_relative_to(BASE.resolve()), 'Artifact escaped own study')
        require(p.is_file() and file_sha(p)==ref['sha256'], 'Actual artifact changed')
        return p

def main():
    snapshot_path = RUN/'snapshots/00000147.json'
    snapshot_sha = '350279fb8c79f54c8060b31af3dc0903700b758d796959ec0c91ed9833390424'
    config_sha = 'a95c3d691a63d6270d26bbe9cacfc923b2cc7780f09e9fdb8bb459a99ffda2f5'
    contract = read(FREEZE/'STUDY_CONTRACT.json','118f668ba25121ffe2b5a670b432889648c6fd34d65a76e310178756b1e7865b')
    config = read(FREEZE/'RUNTIME_CONFIG.json',config_sha)
    snapshot = read(snapshot_path,snapshot_sha)
    require(digest(snapshot['state'])==snapshot['state_sha256'], 'Native snapshot canonical hash')
    require(snapshot['state']['managed']=={} and snapshot['state']['awaiting_audit']=={}, 'Not a completed boundary')
    controller = LocalReadController(contract,BASE)
    controller.restore(snapshot['state']['controller'])
    require(controller.state['phase']=='await_model_decision' and not controller.state['inflight'],'Wrong phase')
    observation_path = RUN/'observations/head_6000.json'
    observation = read(observation_path)
    rebuilt = controller.policy_observation()
    require(rebuilt==observation, 'Policy observation differs from actual restored completed history')
    require(observation['observation_sha256']=='6f91320f4f869b4af095c9e6f2380df0972b2f63baaed491c5190ccd4c5089fd', 'Unexpected observed history')
    require(observation['primary_gate']['passed'] is False, 'Observed gate did not fail')
    scalar_path = OUT/'SCALAR_DIAGNOSTICS.json'
    scalar = read(scalar_path,'03e15140027355d33b31696cb63716c121601f931b26d3858f2a740b5a4d41b6')
    require(scalar['observed_completed_updates']==108000 and scalar['checkpoint_statistics_count']==60 and not scalar['violations'],'Scalar provenance')
    decision = dict(schema='feature_model_continuation_decision_v1',simulation_only=False,
        study_binding=copy.deepcopy(contract['study_binding']),observation_sha256=observation['observation_sha256'],
        policy_source_sha256=contract['policy_source_sha256'],from_step=6000,to_step=None,action='stop',
        selected_by='independent_model_agent_gpu_next_structure_scout',
        selection_basis='actual all12 head6000 audited local feedback and prospectively frozen continuation gate',
        primary_gate=copy.deepcopy(observation['primary_gate']),
        reason='All three marginal folds trail actual sameFIT cold T2; mean trails identity; both mean target WMAPEs worsen versus T2. Four of five frozen criteria fail.',
        new_training_updates_admitted=0,no_parameter_rescue=True,no_earlier_checkpoint_selection=True,
        interpretation_bounds=['Stops only this fixed frozen-representation/linear-head source and protocol.',
            'Noise is not independently calibrated; no statistical significance or convergence claim.',
            'Scratch FIT-inner gap is large; frozen arms have weak FIT and small gap, so not all arms are overfit.',
            '6000 stage budget is administrative; no conclusion that the whole SSL method family fails.'],
        evidence=dict(runtime_snapshot={'path':str(snapshot_path),'sha256':snapshot_sha},
            actual_observation={'path':str(observation_path),'sha256':file_sha(observation_path)},
            scalar_diagnostics={'path':str(scalar_path),'sha256':file_sha(scalar_path)}),
        created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat())
    before=copy.deepcopy(controller.snapshot())
    require(controller.consume_model_decision(decision) is True, 'STOP rejected')
    require(controller.state['phase']=='stopped_fixed_recipe','STOP phase')
    require(controller.consume_model_decision(decision) is False,'Duplicate STOP is not idempotent')
    require(controller.state['chains']==before['state']['chains'],'STOP mutated completed chains')
    decision_ref=emit('MODEL_STOP_DECISION.json',decision)
    summaries=[]
    for arm in ('scratch_mae','random_frozen','identity_ssl_frozen','marginal_ssl_frozen'):
        vals=[c['head_scores']['6000'] for c in observation['chains'].values() if c['arm']==arm]
        inner=sum(v['joint_score'] for v in vals)/3
        fit=scalar['aggregate']['head:'+arm]['FIT_only_checkpoint_means']['6000']['joint_score_mean']
        summaries.append(dict(arm=arm,mean_saved_audited_FIT_joint=fit,mean_local_inner_joint=inner,FIT_minus_inner=fit-inner,
            inner_by_fold=[v['joint_score'] for v in vals],mean_target_WMAPEs=[sum(v['wmape_by_target'][j] for v in vals)/3 for j in range(2)]))
    summary_ref=emit('PRIMARY_6000_SUMMARY.json',dict(schema='feature_primary_6000_model_read_summary_v1',
        decision=decision_ref,actual_observation_sha256=observation['observation_sha256'],
        audited_updates=108000,audited_backward_calls=108000,segments=18,saved_points=60,all12_primary6000_feedback=True,
        actual_sameFIT_T2_mean_joint=sum(x['joint_score'] for x in observation['baseline_metrics'].values())/3,
        arms=summaries,primary_gate=observation['primary_gate'],
        FIT_evidence='saved GPU FIT statistics bound to fresh saved-state decoder audits; not a new CPU model inference',
        query_evidence='actual admitted local scorer receipts after all hash/ID/source/saved-audit gates; no new truth load here',
        interpretation_bounds=decision['interpretation_bounds'],official_score=None,scientific_promotion=False))
    validation=emit('MODEL_STOP_DECISION_VALIDATION.json',dict(schema='feature_stop_pure_controller_validation_v1',passed=True,
        decision=decision_ref,snapshot_sha256=snapshot_sha,actual_observation_file_sha256=file_sha(observation_path),
        observation_exact_from_restored_all12_history=True,gate_failed=True,stop_accepted=True,duplicate_stop_noop=True,
        post_phase=controller.state['phase'],completed_chains_unchanged=True,
        optimizer_updates=0,model_imports=0,query_truth_reads=0,SSH_calls=0,native_launches=0,
        actual_runtime_mutated=False,actual_close_not_yet_executed=True,
        source_hashes={f:file_sha(BASE/'controller_v1'/f) for f in ('stage_controller.py','control_schema.py','runtime_adapter.py')},
        dry_post_controller_state_sha256=controller.snapshot()['state_sha256']))
    argv=[r'D:\python\python.exe','-X','utf8','-B',str(BASE/'controller_v1/runtime_adapter.py'),
        '--config',str(FREEZE/'RUNTIME_CONFIG.json'),'--config-sha',config_sha,
        '--resume-snapshot',str(snapshot_path),'--resume-snapshot-sha',snapshot_sha,
        '--decision',decision_ref['path'],'--decision-sha',decision_ref['sha256'],'--once']
    command='& '+ ' '.join("'"+a.replace("'","''")+"'" for a in argv)
    delivery=emit('MODEL_STOP_DELIVERY.json',dict(schema='feature_primary_model_stop_delivery_v1',decision=decision_ref,
        primary_summary=summary_ref,pure_validation=validation,root_execution_argv=argv,root_PowerShell_close_command=command,
        approved_execution_not_performed_by_emitter=True,expected_native_launches=0,expected_new_optimizer_updates=0,
        expected_phase='stopped_fixed_recipe',old_completed_initial_driver_restart=False,
        closing_semantics='Restore immutable controller snapshot and consume STOP only; no model optimizer load or additional scoring is required.'))
    print(json.dumps(delivery,ensure_ascii=False))

if __name__=='__main__':main()
