"""Git-data publish: new owned branch only, source and aggregate whitelist only."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json
import git_transport_source as transport
ROOT=Path(__file__).resolve().parent
BRANCH='codex/steel2-until11-20261003'
PREFIX='research/steel2_until11_20261003/'
def collect():
    paths=list(ROOT.glob('*.py'))+list((ROOT/'snapshots').rglob('*.py'))+list((ROOT/'snapshots').rglob('bindings.json'))
    for line in ('line_history','line_mechanism'):
        paths+=[p for p in (ROOT/line).rglob('*.py')
                if not {'context_reset','independent_dataaware','independent_additive',
                        'interaction_depth','robust_interaction_gp','hard_model_tree',
                        'constructive_polynomial'}.intersection(p.parts)]
    # New full19 implementation is local until root review/freeze; the completed
    # independent read-only replay and its aggregate provenance may be published.
    for name in ('replay_full_parent.py','FULL_PARENT_REPLAY.json'):
        p=ROOT/'line_parent_audit'/name
        if p.is_file():paths.append(p)
    # Root-read completed history/proposal only; active new implementation is
    # excluded above until a separate source and real-worker engineering gate.
    for family,gate_name in (
            ('hard_model_tree','HARD_MODEL_TREE_HISTORY_ROOT_REVIEW.json'),
            ('constructive_polynomial','CONSTRUCTIVE_POLYNOMIAL_HISTORY_ROOT_REVIEW.json')):
        if (ROOT/'reviews'/gate_name).is_file():
            p=ROOT/'line_mechanism'/family/'HISTORY_AUDIT_AND_PROPOSAL.json'
            if p.is_file():paths.append(p)
    # Explicit completed polynomial generations only. Model/curve files contain
    # fitted coefficients and must stay local, even when a compact report passes.
    for child,gate_name in (
            ('','POLYNOMIAL_ACTUAL_V1_ROOT_REVIEW.json'),
            ('recursion_boundary','POLYNOMIAL_RECURSION_ACTUAL_ROOT_REVIEW.json'),
            ('raw_retention','POLYNOMIAL_RAW_RETENTION_ACTUAL_ROOT_REVIEW.json')):
        if (ROOT/'reviews'/gate_name).is_file():
            pdir=ROOT/'line_mechanism/constructive_polynomial'/child
            for name in ('gmdh_model.py','test_contracts.py','actual_engineering.py',
                         'README.md','TEST_REPORT.json','SOURCE_BINDINGS.json',
                         'PARENT_BINDINGS.json','RESOURCE_GATE.json','ACTUAL_COMPACT.json',
                         'ACTUAL_RESOURCE_GATE.json','review/INDEPENDENT_SOURCE_REVIEW.json',
                         'review/INDEPENDENT_ACTUAL_REVIEW.json'):
                p=pdir/name
                if p.is_file():paths.append(p)
    if (ROOT/'reviews/PHYSICAL_LINK_HANDOFF_ROOT_REVIEW.json').is_file():
        p=ROOT/'line_mechanism/constructive_polynomial/PHYSICAL_LINK_NEXT_PROPOSAL.json'
        if p.is_file():paths.append(p)
    full19=ROOT/'line_parent_audit/full19'
    # Root has personally reviewed this completed implementation and its gates.
    paths+=list(full19.glob('*.py'))
    for name in ('FULL19_ENGINEERING_REPORT.json','TRAINED_COLD_LOAD_TEST.json','FIT_METRIC_TEST_REPORT.json'):
        p=full19/name
        if p.is_file():paths.append(p)
    paired=ROOT/'line_parent_audit/honest_information/paired_branch'
    # Reviewed B11 source and aggregate engineering evidence only. Component
    # NPZs contain fit targets/functions and deliberately remain local.
    paths+=list(paired.glob('*.py'))
    for name in ('PAIRED_CAUSAL_ENGINEERING_REPORT.json','component_hashes.json'):
        p=paired/name
        if p.is_file():paths.append(p)
    world=ROOT/'line_parent_audit/honest_information/teacher_world'
    # Root-reviewed B12 source and aggregate function/engineering evidence.
    # Explicit teacher row bindings, checkpoints and component arrays stay local.
    if (ROOT/'reviews/B12_TEACHER_WORLD_ROOT_ENGINEERING_REVIEW.json').is_file():
        paths+=list(world.glob('*.py'))
        for name in ('TEACHER_WORLD_ENGINEERING_REPORT.json','QUERY_X_FUNCTION_DIAGNOSTIC.json','component_hashes.json'):
            p=world/name
            if p.is_file():paths.append(p)
    independent=ROOT/'line_mechanism/independent_dataaware'
    if (ROOT/'reviews/B13_DATAAWARE_ROOT_ENGINEERING_REVIEW.json').is_file():
        gate=json.loads((ROOT/'reviews/B13_DATAAWARE_ROOT_ENGINEERING_REVIEW.json').read_text('utf-8'))
        if gate['status']=='ROOT_APPROVED_FIXED_BUDGET_INDEPENDENT_GRAPH_NOT_YET_FROZEN':
            paths+=list(independent.glob('*.py'))
            for name in ('READY_FOR_ROOT_REVIEW.json','MECHANISM_TEST_REPORT.json','HISTORY_COVERAGE.json','LIVE_TRAINING_SMOKE.json'):
                p=independent/name
                if p.is_file():paths.append(p)
    if (ROOT/'reviews/GPU_HANDOFF_ROOT_REVIEW.json').is_file():
        for name in ('GPU_HANDOFF_AUDIT.json','GPU_HANDOFF.md'):
            p=ROOT/'gpu_handoff'/name
            if p.is_file():paths.append(p)
    additive=ROOT/'line_mechanism/independent_additive'
    if (ROOT/'reviews/ADDITIVE_DIAGNOSTIC_ROOT_REVIEW.json').is_file():
        paths+=list(additive.glob('*.py'))
        for name in ('ADDITIVE_STOP_REVIEW.json','HISTORY_AUDIT.json',
                     'CONVEX_GAP_DIAGNOSTIC.json','DIAGNOSTIC_TESTS.json','LP_FIRST_FAILURE.json'):
            p=additive/name
            if p.is_file():paths.append(p)
    if (ROOT/'reviews/INTERACTION_OBSERVATION_ROOT_REVIEW.json').is_file():
        # Only completed root-reviewed flat audit files; the head-forensic
        # implementation subdirectory remains local until its own root review.
        idir=ROOT/'line_mechanism/interaction_depth'
        paths+=list(idir.glob('*.py'))
        for name in ('INTERACTION_REVIEW.md','INTERACTION_HISTORY_AUDIT.json'):
            p=idir/name
            if p.is_file():paths.append(p)
        gdir=ROOT/'line_mechanism/robust_interaction_gp'
        paths+=list(gdir.glob('*.py'))
        # Full repeated stage traces exceed the concise-evidence budget;
        # publish the source/result digest index, not the local876KB audit.
        for name in ('ROBUST_STOP_REVIEW.json','HISTORY_AUDIT_COMPACT.json'):
            p=gdir/name
            if p.is_file():paths.append(p)
    forensic_gate=ROOT/'reviews/CP_HEAD_FORENSIC_RESULT_ROOT_REVIEW.json'
    if forensic_gate.is_file():
        gate=json.loads(forensic_gate.read_text('utf-8'))
        if gate['status']=='ROOT_READ_EXACT_REFIT_DIAGNOSTIC_NOT_GENERALIZATION':
            forensic=ROOT/'line_mechanism/interaction_depth/head_forensic'
            paths+=list(forensic.glob('*.py'))+list((forensic/'source_replay').glob('*.py'))
            for name in ('NOTE.md','SOURCE_PLAN.json','ENGINEERING_STATUS.json',
                         'REAL_FORENSIC_REPORT.json','REAL_FORENSIC_STATUS.json'):
                p=forensic/name
                if p.is_file():paths.append(p)
            # Preserve the first adapter failure and its original source timepoint.
            prior=forensic/'versions/v1_c_order_adapter'
            paths+=list(prior.glob('*.py'))
            for name in ('SOURCE_PLAN.json','ENGINEERING_STATUS.json','REAL_FORENSIC_STATUS.json'):
                p=prior/name
                if p.is_file():paths.append(p)
    b14_gate=ROOT/'reviews/B14_PROFILED_CP_ROOT_RESULT_REVIEW.json'
    if b14_gate.is_file():
        gate=json.loads(b14_gate.read_text('utf-8'))
        if gate['status']=='ROOT_REVIEWED_ACTIVE_MECHANISM_NO_GENERALIZATION_GAIN':
            profiled=ROOT/'line_mechanism/interaction_depth/profiled_cp'
            paths+=list(profiled.glob('*.py'))
            for name in ('TEST_REPORT.json','WORKER_SMOKE.json','review/SOURCE_REVIEW.json'):
                p=profiled/name
                if p.is_file():paths.append(p)
            # Only the completed flat source/audit. New cross_transfer subtree is
            # still under implementation and must never enter this whitelist.
            audit=ROOT/'line_mechanism/interaction_depth/variable_projection_audit'
            paths+=list(audit.glob('*.py'))
            for name in ('AUDIT.json','REVIEW.md','BOUNDED_CONTRACTS.json','BOUNDED_HELPER_README.md'):
                p=audit/name
                if p.is_file():paths.append(p)
    b15_gate=ROOT/'reviews/B15_CROSS_TRANSFER_ROOT_ENGINEERING_REVIEW.json'
    if b15_gate.is_file():
        gate=json.loads(b15_gate.read_text('utf-8'))
        if gate['status']=='ROOT_APPROVED_FIXED_CROSS_TRANSFER_PROTOCOL_NOT_YET_FROZEN':
            cross=ROOT/'line_mechanism/interaction_depth/variable_projection_audit/cross_transfer'
            paths+=list(cross.glob('*.py'))
            for name in ('PROTOCOL.md','SOURCE_BINDINGS.json','TEST_REPORT.json',
                         'WORKER_SMOKE.json','ACCEPTED_BODY_COLD.json','review/SOURCE_REVIEW.json'):
                p=cross/name
                if p.is_file():paths.append(p)
    # Completed flat coverage evidence only. Active tangent implementation and
    # any serialized weights/row bindings remain local until a separate gate.
    if (ROOT/'reviews/PARENT_TANGENT_COVERAGE_ROOT_REVIEW.json').is_file():
        audit=ROOT/'line_parent_audit/tangent_audit'
        for name in ('AUDIT_AND_PROPOSAL.md','COVERAGE_AND_BINDINGS.json',
                     'HISTORICAL_PARAMETER_TANGENT.json'):
            p=audit/name
            if p.is_file():paths.append(p)
    tangent_gate=ROOT/'reviews/PARENT_TANGENT_SOURCE_ROOT_REVIEW.json'
    if tangent_gate.is_file():
        # Root-read immutable source/synthetic evidence only, not the ongoing
        # actual benchmark/worker helper, arrays, labels or serialized models.
        gate=json.loads(tangent_gate.read_text('utf-8'))
        if gate['status']=='ROOT_PERSONALLY_READ_SOURCE_SYNTHETIC_APPROVED_BOUNDED_ACTUAL_ENGINEERING_ONLY':
            tangent=ROOT/'line_parent_audit/tangent_audit/implementation'
            for name in ('parent_tangent.py','lad_map.py','stage_binding.py',
                         'test_contracts.py','README.md','SOURCE_BINDINGS.json',
                         'TEST_REPORT.json','ENGINEERING_REPORT.json','review/SOURCE_REVIEW.json'):
                p=tangent/name
                if p.is_file():paths.append(p)
    actual_gate=ROOT/'reviews/PARENT_TANGENT_ACTUAL_ROOT_REVIEW.json'
    if actual_gate.is_file():
        gate=json.loads(actual_gate.read_text('utf-8'))
        if gate['status']=='ROOT_REVIEWED_CERTIFIED_INFIT_TANGENT_INTERNAL_NEGATIVE_STOP':
            tangent=ROOT/'line_parent_audit/tangent_audit/implementation'
            # Explicit completed-source/aggregate list only. WORKER_SMOKE and
            # cold bindings contain local row/provenance structures; never
            # publish them, arrays or models. The honest_world child is separate
            # and remains unreviewed/source-only, outside this gate.
            for name in ('actual_smoke.py','worker_template.py','model_common.py',
                         'ACTUAL_SUMMARY.json','ACTUAL_REVIEW.md',
                         'ACTUAL_BENCHMARK_INITIAL.json','ACTUAL_BENCHMARK.json',
                         'ACTUAL_ENGINEERING_ERROR_TARGET_LAYOUT.json',
                         'review/ACTUAL_ENGINEERING_REVIEW.json'):
                p=tangent/name
                if p.is_file():paths.append(p)
    if (ROOT/'reviews/OBLIVIOUS_TREE_HISTORY_ROOT_REVIEW.json').is_file():
        p=ROOT/'line_mechanism/oblivious_tree/HISTORICAL_COVERAGE_AUDIT.json'
        if p.is_file():paths.append(p)
    honest_gate=ROOT/'reviews/HONEST_WORLD_TANGENT_SOURCE_ROOT_REVIEW.json'
    if honest_gate.is_file():
        gate=json.loads(honest_gate.read_text('utf-8'))
        if (gate['status']=='ROOT_READ_SOURCE_SYNTHETIC_APPROVED_ONCE_BOUNDED_HONEST_WORLD_ACTUAL_ENGINEERING'
                and gate.get('independent_source_review_blockers')==0):
            honest=ROOT/'line_parent_audit/tangent_audit/honest_world'
            # Root-read fixed source and compact provenance only. Actual helper
            # is still being written; 854KB explicit world row bindings remain
            # local even after future formal source freezing.
            for name in ('honest_world.py','audit_bindings.py','test_honest_world.py',
                         'README.md','AUDIT_REPORT.json','SOURCE_GATE_REPORT.json',
                         'FREEZE_DEPENDENCIES.json','HELPER_BINDINGS.json',
                         'TEST_REPORT.json','RESOURCE_GATE.json',
                         'review/HONEST_WORLD_SOURCE_REVIEW.json'):
                p=honest/name
                if p.is_file():paths.append(p)
    honest_actual_gate=ROOT/'reviews/HONEST_WORLD_TANGENT_ACTUAL_ROOT_REVIEW.json'
    if honest_actual_gate.is_file():
        gate=json.loads(honest_actual_gate.read_text('utf-8'))
        if gate['status']=='ROOT_READ_ACTUAL_ENGINEERING_APPROVED_HEAD_ZERO_PILOT':
            honest=ROOT/'line_parent_audit/tangent_audit/honest_world'
            # Completed root-read source and compact aggregate evidence only.
            # Full actual summary, cold bindings, row indices and models stay local.
            for name in ('actual_engineering.py','worker_template.py','ACTUAL_COMPACT.json',
                         'ACTUAL_REVIEW.md','ACTUAL_RESOURCE_GATE.json',
                         'READER_SOURCE_AUDIT.json','review/HONEST_WORLD_ACTUAL_REVIEW.json'):
                p=honest/name
                if p.is_file():paths.append(p)
    for name in ('SUPERVISOR.txt','SETTINGS.json','RESEARCH_PLAN.json','INPUT_PROVENANCE.json',
                 'RESEARCH_GRAPH.json','REVIEW_LEDGER.json','POLICY_REPLAY.json','CURRENT_STATE.json','FINAL_REPORT.md',
                 'METADATA_CORRECTIONS.json','CPU_GPU_HANDOFF.txt'):
        if (ROOT/name).is_file():paths.append(ROOT/name)
    paths+=list((ROOT/'proposals').glob('*.json'))+list((ROOT/'reviews').glob('*.json'))+list((ROOT/'feedback_snapshots').glob('*.json'))
    approved_names={'HISTORY_STRUCTURE_PLAN.md','MECHANISM_TEST_REPORT.json','PILOT_CONFIGS.json',
                    'FROZEN_PROPOSALS.json','MECHANISM_NOTES.json','TEST_REPORT.json',
                    'CHILD_PROPOSAL.json','CHILD_PROPOSAL.md','CHILD_TEST_REPORT.json',
                    'CHILD_EVIDENCE.json','FROZEN_CHILD_PROPOSALS.json',
                    'PILOT_CAUSAL_REVIEW.json','PILOT_CAUSAL_DIAGNOSTICS.json',
                    'TABM_HISTORY_AUDIT.json','WARM_FUNCTION_COVERAGE.json',
                    'WARM_FULL_FUNCTION_REVIEW.json','LIVE_WARM_BOUNDARY_AUDIT.json',
                    'NEXT_TEST_REPORT.json','LIVE_TRAINING_SMOKE.json',
                    'NEXT_PROPOSAL.md','COMPLETE_PRESSURE_FEEDBACK.json',
                    'FROZEN_DECODER_PROPOSALS.json','DECODER_TEST_REPORT.json',
                    'DECODER_PROPOSAL.md','B05_FEEDBACK.json','B06_CAUSAL_REVIEW.json',
                    'DIAGNOSIS.json','ENGINEERING_TEST_REPORT.json','FROZEN_DEPTH2_PROPOSALS.json',
                    'FROZEN_COMMON_EXP_PROPOSALS.json','COMMON_EXP_PROPOSAL.md',
                    'COMMON_EXP_TEST_REPORT.json','HISTORY_COVERAGE_AUDIT.json',
                    'FIT_ONLY_FUNCTION_DIAGNOSTIC.json','FIT_ONLY_DIAGNOSTICS.json',
                    'FROZEN_DEPTH3_PROPOSALS.json',
                    'DIAGNOSTIC_PROPOSAL.json','ADAM_FIRST_UPDATE_AGGREGATE.json',
                    'FIT_METRIC_PROTOTYPE_AGGREGATE.json','FIT_METRIC_TEST_REPORT.json',
                    'CONTEXT_HISTORY_AUDIT.json','NO_NEW_PROPOSAL.json',
                    'CONDITIONAL_SIGNAL_REVIEW.json','BOUNDARY_TEST_REPORT.json'}
    for line in ('line_history','line_mechanism'):
        for p in (ROOT/line).rglob('*'):
            # The additive graph is still being audited; incomplete source and
            # engineering artifacts cannot enter the root-reviewed evidence set.
            if {'independent_additive','interaction_depth','robust_interaction_gp'}.intersection(p.parts):continue
            if p.is_file() and p.name in approved_names:paths.append(p)
    entries=[]
    for p in sorted(set(paths)):
        b=p.read_bytes()
        if len(b)>600_000:raise ValueError('Aggregate/source unexpectedly large: '+str(p))
        if p.suffix=='.json':
            def check(v):
                if isinstance(v,dict):
                    for k,w in v.items():
                        if k in ('sample_id','pred_tap_iron','pred_tap_time_len','truth','fit_idx','query_idx','valid_idx','train_idx','memory_y','memory_x'):
                            raise ValueError('Row-level field outside publication scope: '+k)
                        check(w)
                elif isinstance(v,list):
                    if len(v) in (322,689,2754,2065):raise ValueError('Unexpected row-count array')
                    for w in v:check(w)
            check(json.loads(b.decode('utf-8-sig')))
        entries.append(dict(path=PREFIX+p.relative_to(ROOT).as_posix(),mode='100644',type='blob',content=b.decode('utf-8-sig')))
    (ROOT/'PUBLICATION_MANIFEST.json').write_text(json.dumps(dict(branch=BRANCH,source_aggregate_only=True,
        raw_rows_weights_packages_published=False,other_index_head_modified=False,
        files=[dict(path=x['path'],sha256=hashlib.sha256(x['content'].encode()).hexdigest()) for x in entries]),indent=2)+'\n','utf-8')
    return entries
def main(dry_run):
    entries=collect()
    if dry_run:return dict(validated_source_aggregate_only=True,files=len(entries))
    transport.TOKEN=transport.credential()
    state_path=ROOT/'PUBLICATION_STATE.json'
    state=json.loads(state_path.read_text('utf-8')) if state_path.exists() else {}
    ref=transport.api('git/ref/heads/'+BRANCH,missing_ok=True)
    if ref and ref['object']['sha']!=state.get('commit'):raise RuntimeError('Unowned or changed remote branch; refuse overwrite')
    parent=ref['object']['sha'] if ref else transport.api('git/ref/heads/codex/steel2-until22-20261002')['object']['sha']
    pc=transport.api('git/commits/'+parent)
    tree=transport.api('git/trees',dict(base_tree=pc['tree']['sha'],tree=entries))
    if tree['sha']==pc['tree']['sha']:return dict(status='unchanged',branch=BRANCH,commit=parent)
    commit=transport.api('git/commits',dict(message='Update isolated CPU mechanism-depth evidence and causal controlled source snapshots',tree=tree['sha'],parents=[parent]))
    if ref:
        if transport.api('git/ref/heads/'+BRANCH)['object']['sha']!=parent:raise RuntimeError('Remote changed; refuse overwrite')
        transport.api('git/refs/heads/'+BRANCH,dict(sha=commit['sha'],force=False),method='PATCH')
    else:transport.api('git/refs',dict(ref='refs/heads/'+BRANCH,sha=commit['sha']))
    verified=transport.api('git/ref/heads/'+BRANCH)['object']['sha']
    if verified!=commit['sha']:raise RuntimeError('Publication verification failed')
    result=dict(status='published',branch=BRANCH,commit=verified,files=len(entries),time=datetime.now(timezone.utc).isoformat(),raw_rows_published=False,other_index_head_modified=False)
    state_path.write_text(json.dumps(result,indent=2)+'\n','utf-8');return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dry-run',action='store_true');print(json.dumps(main(p.parse_args().dry_run),ensure_ascii=False))
