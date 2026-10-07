"""Stdlib source/provenance snapshot only; never imports scientific backend."""
import ast,sys
import common as c
def freeze():
    report=c.read(c.H/'CONTRACT_REPORT.json')
    if report['status']!='STDLIB_CONTRACT_PASS' or report['actual_fit_calls']!=0 or report['numeric_imports']!=0:raise ValueError('Executed zero-fit contracts required')
    for name in ('common.py','packet_prepare.py','fit_worker.py','cold_worker.py','scorer.py','run.py','contracts.py','freeze_ready.py','science.py'):
        compile(ast.parse((c.H/name).read_text('utf-8-sig')),str(c.H/name),'exec')
    original=c.read(c.H/'PROVENANCE/science_ancestry/SOURCE_READY.json');verified={}
    for rel,digest in original['files'].items():
        if c.sha(c.H/'PROVENANCE/science_ancestry'/rel)!=digest:raise ValueError('Original seven science bindings drift')
        verified[rel]=digest
    migration=c.read(c.H/'PROVENANCE/MIGRATION_MANIFEST.json')
    for record in migration['records']:
        if c.sha(record['source'])!=record['sha256'] or c.sha(record['destination'])!=record['sha256']:raise ValueError('Migration provenance drift')
    if c.sha(c.H/'science.py')!=c.SCI_HASH:raise ValueError('Scientific recipe unchanged required')
    bindings=c.read(c.R/'evidence/INPUT_AND_HISTORY_MANIFEST.json')
    inputs={r['destination']:r['sha256'] for r in bindings['copied_inputs'] if '/dev1/' not in r['destination'].replace('\\','/')}
    for path,digest in inputs.items():
        if c.sha(path)!=digest:raise ValueError('Frozen steel3 input byte hash drift')
    external=[c.R/'research_kernel/boundaries.py',c.R/'evidence/INPUT_AND_HISTORY_MANIFEST.json',c.R/'SETTINGS.json',
        __import__('pathlib').Path(r'D:\AI+钢铁2\research\20261003_causal_reset\service_objective\teacher_adapter.py'),
        __import__('pathlib').Path(r'D:\AI+钢铁2\research\20261003_causal_reset\reviews\LATENT_POOL_PARENT_ROOT_BOUNDARY_AUDIT.json')]
    audit=c.read(external[-1]);peer=c.read(c.H/'PROVENANCE/GRAPH_DIFFUSION_INDEPENDENT_SOURCE_REVIEW.json')
    source=[str(p.relative_to(c.H)).replace('\\','/') for p in c.H.glob('*.py')]+['PROTOCOL.md','CONTRACT_REPORT.json']
    source += [str(p.relative_to(c.H)).replace('\\','/') for folder in ('PROVENANCE','runtime_primitives') for p in (c.H/folder).rglob('*') if p.is_file()]
    settings=c.profile()
    ready=dict(status='SOURCE_READY_STDLIB_CONTRACT_PASS_ROOT_ACTUAL_GATE_PENDING',new_home=str(c.H),science_recipe_changed=False,
          source_hashes={r:c.sha(c.H/r) for r in sorted(source)},external_source_hashes={str(p):c.sha(p) for p in external},input_hashes=inputs,
          science_sha256=c.SCI_HASH,original_seven_verified=verified,original_adapter_unrun=True,
          science_peer_review_status=peer['status'],old_roots_read_only=True,
          mechanism='Independent raw-Time screened multihop fit-only label field vs exact one-hop original-label control',
          official_array_decodes_this_migration=0,actual_fit_calls=0,model_loads=0,capsules_prepared=False,actual_execution_started=False,
          contracts=report,expected_future_counts=dict(fit_calls=4,sparse_solves=2,fresh_states=4,epochs=0,optimizer_updates=0,vjp_calls=0),
          expected_stage_rows={'selected':{'fit':1100,'query':276},'refit':{'fit':1376,'query':689}},
          resource_profile=dict(native_threads=1,busy_cap=settings['total_cpu_cap'],settings_sha256=c.sha(c.R/'SETTINGS.json'),
                                preflight_free_gib=settings['preimport_min_gib'],runtime_free_gib=settings['runtime_reserve_gib'],worker_budget_gib=settings['default_unknown_worker_gib']),
          parent_recipe_hash=audit['parent_recipe_hash'],parent_stage_hash=audit['metadata_sha256'],
          physical_target_roles={'prepare':'FIT-only A or TR target decoding','fit_worker':'current FIT capsule only; no official dataset reader',
             'cold_worker':'target-free input and fitted state only','scorer':'B truth only after four cold states; no model fit/load'},
          future_execution_order=['python -X utf8 -B run.py --preflight','python -X utf8 -B packet_prepare.py','python -X utf8 -B run.py --pair','python -X utf8 -B scorer.py'],
          failure_resume='python -X utf8 -B run.py --resume-cold (only after all four persisted fits; zero new fits)',
          release_pipeline_state='PENDING_SOURCE_AND_RESULT_REVIEW; four real final states, not eight duplicated checkpoints',
          numerical_adapter_validation='NOT_RUN',official_gain=False,automatic_dev1_or_fullfit=False)
    c.write(c.H/'READY.json',ready)
    c.write(c.H/'ROOT_GATE_REQUIRED_TEMPLATE.json',dict(status='TEMPLATE_NOT_AUTHORIZED',ready_sha256=c.sha(c.H/'READY.json'),
        required_approval_status='ROOT_APPROVED_FIXED_DEV0_GRAPH_PAIR',source_accepted=False,query_truth_absent_from_fit_worker=False,
        fit_calls=4,sparse_solves=2,fresh_states=4,parent_recipe_hash=audit['parent_recipe_hash']))
    c.write(c.H/'RELEASE_PIPELINE_PENDING.json',dict(status='SOURCE_ONLY_NOT_FIT_NOT_RELEASE_CANDIDATE',fold='dev0',
        ready_sha256=c.sha(c.H/'READY.json'),science_sha256=c.SCI_HASH,actual_fit_calls=0,trained_targets=['Time'],
        units={'Iron':'ton','Time':'minute'},metric='MAE',data_hash=next(v for k,v in inputs.items() if k.endswith('dataset.npz')),
        parent_recipe_hash=audit['parent_recipe_hash'],parent_stage_hash=audit['metadata_sha256'],fit_hash=None,query_hash=None,
        future_report='REPORT.json',report_will_bind='Actual stage capsule hashes and canonical FIT/query IDs, same-fold parent absolute score, exact-control score, four fresh-state receipts',
        pipeline_state='PENDING_ROOT_REVIEW',metrics=None,official_gain=False))
    print('READY_SHA256='+c.sha(c.H/'READY.json'));print('SCIENCE_SHA256='+c.SCI_HASH)
if __name__=='__main__':freeze()
