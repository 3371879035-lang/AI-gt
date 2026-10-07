"""Root-read policy replay and structural choice, with actual provenance limits."""
from pathlib import Path
import json
from runner import ROOT,put,sha,now,read

def main():
    folder=ROOT/'model_dream'
    manifest=read(folder/'ARTIFACT_MANIFEST.json')
    for item in manifest['files']:
        path=Path(item['path'])
        if not path.resolve().is_relative_to(folder) or sha(path)!=item['sha256']:
            raise ValueError('Model Dream source/report changed')
    report=read(folder/'MODEL_DREAM_FINAL_REPORT.json')
    plan=read(folder/'SINGLE_SELECTED_MECHANISM_SOURCE_PLAN.json')
    audit=read(folder/'D1_D2_EXACT_COVERAGE_SELF_AUDIT.json')
    for item in plan['input_feedback']+audit['actual_read_source_bindings']:
        if sha(item['path'])!=item['sha256']:raise ValueError('Actual causal feedback/source differs')
    results={name:read(folder/(name+'_replay.json')) for name in ('policy_v0','baseline_static','policy_v1')}
    if [(r['attempts'],r['known_valid_families']) for r in results.values()]!=[(12,7),(12,9),(8,8)]:
        raise ValueError('Reported policy replay changed')
    if any(r['positive_parent_gain_found'] for r in results.values()):raise ValueError('False policy quality premise')
    review=dict(status='ROOT_MODEL_SOURCE_REPLAY_AND_SINGLE_PROPOSAL_REVIEWED',time=now(),
        independent_model='gpt-6.1-sol',model_wrote_and_revised_policy=True,
        root_approved_source_only_first_implementation=plan['id'],
        policy_replay_has_future_score_gain=False,live_dispatch_adapter_approval_separate=True,
        structural_choice='True strong BODY/head-dependence transfer; D2 demoted by model after equivalence audit',
        no_complete_paper_or_blinded_meta_generalization_claim=True,
        same_attempt_cap_results={k:dict(attempts=v['attempts'],valid_families=v['known_valid_families']) for k,v in results.items()},
        provenance_limit=read(folder/'INPUT_BINDING_DRIFT_NOTE.json')['history_warning'],
        world_source_past_ledger_byte_reconstruction=read(ROOT/'reviews/DREAM_PAST_INPUT_RECONSTRUCTION.json'),
        source_files={n:sha(folder/n) for n in ('policy_v0.py','policy_v1.py','replay.py','contracts.py','baseline_static.py')},
        evidence_files={n:sha(folder/n) for n in ('MODEL_DREAM_FINAL_REPORT.json','SINGLE_SELECTED_MECHANISM_SOURCE_PLAN.json',
            'D1_D2_EXACT_COVERAGE_SELF_AUDIT.json','NEW_FEEDBACK_MODEL_OBSERVATION.json','CONTRACT_TEST_RESULTS.json')},
        actual_model_training_started=False,unknown_outcome_not_fabricated=True,
        body_C1_C2_labels_are_training_not_untouched_evaluation=True)
    put(ROOT/'reviews/MODEL_DREAM_ROOT_REVIEW.json',review)
    print(json.dumps(dict(status=review['status'],next_source_plan=plan['id']),ensure_ascii=False))

if __name__=='__main__':main()
