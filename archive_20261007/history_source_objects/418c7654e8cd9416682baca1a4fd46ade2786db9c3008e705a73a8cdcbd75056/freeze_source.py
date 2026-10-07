"""Explicit SOURCE-only copies/hash manifests. No numeric imports, arrays or model loads."""
import hashlib,json,pathlib,shutil,sys
H=pathlib.Path(__file__).resolve().parent;GRAPH=H.parents[1];R=GRAPH.parents[1]
OLD=pathlib.Path(r'D:\AI+钢铁2\research\20261001_until20')
def read(p):return json.loads(pathlib.Path(p).read_text('utf-8-sig'))
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def save(p,v):pathlib.Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n','utf-8')
def main():
    replay_only=sys.argv[1:]==['--replay-only']
    if sys.argv[1:] not in ([],['--replay-only']):raise ValueError('Explicit source-only freeze mode')
    if (H/'PAIR_START.json').exists() or ((H/'ROOT_GATE.json').exists() and (replay_only or read(H/'ROOT_GATE.json')['status']!='ROOT_APPROVED_ANCHOR_REPLAY_ONLY')):raise ValueError('Do not refreeze admitted pair/replay source')
    provenance={};canon=OLD/'parent_engine/canonical/canonical_source'
    manifest=read(canon/'SOURCE_MANIFEST.json')
    for rel,expected in manifest.items():
        source=canon/rel
        if sha(source)!=expected:raise ValueError('Source ancestry drift')
        target=H/'sealed/canonical_source'/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
        provenance[target.relative_to(H).as_posix()]=dict(source=str(source),sha256=expected)
    for name,source in (
        ('warm_sharpness.py',pathlib.Path(r'D:\AI+钢铁2\research\20261002_until22\snapshots\19c608ff0c59b37bfb9b\warm_sharpness.py')),
        ('sharpness.py',pathlib.Path(r'D:\AI+钢铁2\research\20261002_until22\snapshots\19c608ff0c59b37bfb9b\sharpness.py')),
        ('W07_RECIPE.json',OLD/'parent_engine/w07/W07_RECIPE.json')):
        target=H/'sealed'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
        provenance[target.relative_to(H).as_posix()]=dict(source=str(source),sha256=sha(source))
    save(H/'COPY_PROVENANCE.json',dict(status='EXACT_SOURCE_COPIES_NO_MODEL_COPIES',files=provenance,old_roots_modified=False))
    inventory=read(H.parent/'BUNDLE_INVENTORY.json');inputs={}
    for stage in inventory['stages'].values():
        for a in stage['canonical_artifacts']:inputs[a['path']]=a['sha256']
        for member in stage['mutable13']:
            for kind in ('checkpoint','metadata','source'):inputs[member[kind]['path']]=member[kind]['sha256']
    for stage in ('selected','refit'):
        for suffix in ('.npz','.json'):
            p=GRAPH/'CAPSULES'/(stage+suffix);inputs[str(p)]=sha(p)
    for p in (H.parent/'BUNDLE_INVENTORY.json',R/'assets/frozen_inputs/data/parents_w07/dev0/metadata.json',R/'assets/frozen_inputs/data/parents_w07/dev0/predictions.npz',R/'assets/frozen_inputs/data/dataset.npz',R/'assets/frozen_inputs/data/protocol.json'):
        inputs[str(p)]=sha(p)
    external={str(p):sha(p) for p in [GRAPH/'common.py',GRAPH/'packet_prepare.py',R/'research_kernel/boundaries.py',*sorted((GRAPH/'runtime_primitives').glob('*.py')),
        pathlib.Path(r'D:\AI+钢铁2\research\20261003_causal_reset\service_objective\teacher_adapter.py')]}
    for source in provenance.values():external[source['source']]=source['sha256']
    sciencefiles=[H/'learner.py',H/'full_replayer.py',H/'anchor_common.py',H/'sealed/warm_sharpness.py',H/'sealed/sharpness.py',H/'sealed/W07_RECIPE.json',*sorted((H/'sealed/canonical_source').rglob('*.py'))]
    sciencehash=hashlib.sha256(json.dumps({p.relative_to(H).as_posix():sha(p) for p in sciencefiles},sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if (H/'SCIENCE.json').exists() and (H/'REPLAY_START.json').exists() and read(H/'SCIENCE.json')['science_sha256']!=sciencehash:raise ValueError('Science changed after actual replay; new root disposition required')
    save(H/'SCIENCE.json',dict(science_sha256=sciencehash,files={p.relative_to(H).as_posix():sha(p) for p in sciencefiles}))
    # Enumerate SOURCE artifacts only, not execution receipts or previous READY.
    sourcepaths=[*sorted(H.glob('*.py')),*sorted(H.glob('*.md')),H/'COPY_PROVENANCE.json',H/'INTERFACE.json',H/'CONTRACT_REPORT.json',H/'SCIENCE.json',*sorted((H/'sealed').rglob('*'))]
    if replay_only:sourcepaths=[H/n for n in ('anchor_common.py','full_replayer.py','learner.py','prepare_worker.py','replay_controller.py','SCIENCE.json','COPY_PROVENANCE.json','INTERFACE.json','CONTRACT_REPORT.json')]+list((H/'sealed').rglob('*'))
    if not replay_only:sourcepaths.append(H/'SYNTHETIC_DEFERRED.json')
    sources={p.relative_to(H).as_posix():sha(p) for p in sourcepaths if p.is_file()}
    output=H/('REPLAY_READY.json' if replay_only else 'READY.json')
    save(output,dict(status='SOURCE_READY_ONLY_NO_OFFICIAL_REPLAY_OR_FIT',science_sha256=sciencehash,source_hashes=sources,
        external_source_hashes=external,input_hashes=inputs,stdlib_contract_report=read(H/'CONTRACT_REPORT.json'),
        source_replayer_implemented=True,source_iterative_caller_implemented=True,actual_replay_started=False,actual_fit_started=False,
        epochs=20,seed=261002,fit_calls_budget=4,fresh_terminal_states_budget=4,stage_fit_counts=[1100,1376],stage_query_counts=[276,689],
        resource_contract=dict(worker_budget_gib=1.4,native_threads=1,preimport_gib=5.9,runtime_reserve_gib=5.,cpu_cap_source='Current R3 SETTINGS.json'),
        reverse_batch_tolerance_min=1e-4,reverse_batch_tolerance_ton=1e-8,sameorder_fresh_exact=True,epoch0_parent_exact=True,
        synthetic_numeric_contract=read(H/'SYNTHETIC_DEFERRED.json') if (H/'SYNTHETIC_DEFERRED.json').exists() else None,
        release_pipeline_state='NATIVE_INTERFACE_DECLARED_NOT_REGISTERED_REVIEWED_ADMITTED_OR_RUN'))
    print(json.dumps(dict(status='SOURCE_ONLY_FROZEN',science_sha256=sciencehash,ready_path=str(output),ready_sha256=sha(output)),indent=2))
if __name__=='__main__':main()
