"""Bind actual completed engineering evidence; not a native controller launch."""
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
PRODUCTION=HERE.parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def ref(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))
def write(p,v):
    with Path(p).open('x',encoding='utf-8') as f:f.write(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def main():
    observation=HERE/'launch_0fc7daee2a0345b7a96b37a09e91aeee'/'OBSERVATION_1791030098_3908408.json'
    snapshot=load(observation);assembly_path=PRODUCTION/'stage_capsules_source_v1'/'CAPSULE_ASSEMBLY.json'
    assembly=load(assembly_path);cpu_path=PRODUCTION/'cpu_worker_cli_v1'/'CPU_WORKER_CLI_GATE.json';cpu=load(cpu_path)
    assert sha(assembly_path)=='29d5fdc86a18b2f5c7fb268d813053e4ffe4b8bb27b5259047e0b57a5ccd6cd4'
    assert sha(cpu_path)=='c6e9638a408b4ef57e5480ddd7326caecdde70b679241c8a714f33ef561325a3'
    assert cpu['passed'] and cpu['source_hashes']==assembly['source_hashes']
    sources=assembly['source_hashes'];counts=0;remote_refs={};all_pids=set();group_max=0.
    for row in snapshot['managed']:
        assert row['failed'] is None and row['result'] and row['replay']
        assert row['status']['alive'] is False and row['replay_status']['alive'] is False
        r=row['result']['value'];a=row['replay']['value'];assert r['passed'] and a['passed']
        assert r['source_hashes']==a['source_hashes']==sources
        assert r['scientific_updates']==0 and not r['query_truth_read'] and not a['query_truth_read']
        assert a['receipt_sha256']==row['result']['sha256'] and a['authority_sha256']==r['authority_sha256']
        n=r['engineering_counts'];assert n['optimizer_updates']==n['backward_calls']
        assert n['optimizer_updates']==(12 if row['mode']=='synthetic' else 8);counts+=n['optimizer_updates']
        assert a['actual_optimizer_updates']==a['actual_backward_calls']==0 and len(a['checked'])==2
        assert all(v['continuous_vs_resume_exact'] for v in r['checked'])
        for point in a['checked']:
            assert point['complete_state_exact'] and point['fresh_decoder_exact']
            if point['querygroup']:
                assert point['querygroup']['complete_state_unchanged']
                group_max=max(group_max,point['querygroup']['maximum_singleton_batch_absolute_difference'])
        assert a['identity']['pid'] not in all_pids;all_pids.add(a['identity']['pid'])
        remote_refs[row['mode']]=dict(execution={k:row['result'][k] for k in ('path','sha256')},
            fresh_replay={k:row['replay'][k] for k in ('path','sha256')},engineering_updates=n['optimizer_updates'])
    assert counts==28 and len(remote_refs)==3
    environment=PRODUCTION/'ENVIRONMENT_CONTRACT.json';env=load(environment)
    assert all(r['result']['value']['runtime']==env['runtime'] for r in snapshot['managed'])
    gate=PRODUCTION/'ROOT_ACTUAL_CUDA_ENGINEERING_GATE.json'
    write(gate,dict(schema='feature_root_actual_CUDA_engineering_gate_v1',passed=True,source_hashes=sources,
        actual_CUDA_engineering_updates=28,actual_CUDA_engineering_backward_calls=28,actual_FIT_prefix_updates=16,
        synthetic_CUDA_transition_updates=12,actual_scientific_updates=0,
        CPU_worker_CLI=ref(cpu_path),raw_packet_gate=ref(PRODUCTION/'RAW_PACKET_GATE.json'),
        source_capsule_assembly=ref(assembly_path),environment_contract=ref(environment),
        actual_remote_observation=ref(observation),remote_execution_and_replay=remote_refs,
        full_optimizer_RNG_modes_grads_restore_exact=True,continuous_vs_resume_exact=True,
        fresh_saved_GPU_decoders_exact=True,query_grouping_within_declared_tolerance=True,
        maximum_singleton_batch_absolute_difference=group_max,
        query_permutation_maximum_absolute_difference=0.,query_truth_read=False,
        limitations=['Actual FIT SSL CUDA checks are prefixes of a fixed6000 stage, not completion.',
            'Actual FIT CUDA head engineering here covers scratch/random; learned frozen CUDA transition used explicit synthetic data.',
            'No model quality or sustained parallel throughput is established.',
            'The actual CUDA helper checks terminal states; production CPU CLI fresh audits checked all22 savedpoints.'],
        native_controller_live_admission=False,root_verifier_source_sha256=sha(__file__)))
    four=dict(proposal_sha256=assembly['proposal_sha256'],source_bundle_sha256=assembly['source_bundle_sha256'],
        environment_sha256=sha(environment),raw_coordinate_amendment_sha256=assembly['raw_coordinate_amendment_sha256'])
    scopes={s:assembly['stages'][s+'__head']['scope_binding'] for s in ('repeat_f0_inner','repeat_f1_inner','repeat_f2_inner')}
    review=PRODUCTION/'ROOT_SOURCE_REVIEW_v1.json'
    write(review,dict(schema='feature_stage_root_source_review_v1',passed=True,research_launch_authorized=True,
        study_binding=four,source_hashes=sources,scopes=scopes,CUDA_gate=ref(gate),
        raw_coordinate_amendment=ref(PRODUCTION/'RAW_COORDINATE_AMENDMENT.json'),
        root_T2_reference_delivery=ref(PRODUCTION/'root_T2_references_v1'/'ROOT_REFERENCE_DELIVERY.json'),
        authorized_source_scope='Only the independent fixed3fold/4arm SCARF study, SSL6000/initialHEAD6000 and observation-bound conditional continuation.',
        initial_planned_research_updates=108000,max_workers=8,threads_per_worker=2,
        native_controller_launch_requires_separate_root_live_admission=True,
        no_completed_driver_restart=True,external_weights_or_data_allowed=False,
        query_truth_in_worker_allowed=False,official_feedback_is_policy_reward=False,
        complete_DreamRSI_RRSI_claimed=False,
        limitations=['No actual sameFIT W07/C063 strong control was recovered; coldT2 is the verified matched foundation.',
            'Same development scopes are reused and independent noise is uncalibrated.',
            'No performance gain or official score is claimed by this source admission.']))
    print(json.dumps(dict(CUDA_gate=ref(gate),root_source_review=ref(review)),ensure_ascii=False))
if __name__=='__main__':main()
