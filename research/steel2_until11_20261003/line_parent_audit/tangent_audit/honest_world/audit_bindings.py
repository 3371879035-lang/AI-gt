"""Metadata/source/hash-only audit. Never imports numerical/model libraries."""
import hashlib,json,pathlib,struct
HERE=pathlib.Path(__file__).resolve().parent
B=HERE.parents[1]
OLD=B/'honest_information/teacher_world'
ROOT=B.parent
H=ROOT.parent/'20261001_until20'

def read(path):return json.loads(pathlib.Path(path).read_text(encoding='utf-8-sig'))
def sha(path):return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
def ih(rows):return hashlib.sha256(b''.join(struct.pack('<q',int(i)) for i in rows)).hexdigest()
def fingerprint(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def canonical_recipe_hash():
    base=H/'parent_engine/canonical';source=base/'canonical_source'
    manifest=read(source/'SOURCE_MANIFEST.json')
    for name,digest in manifest.items():
        if sha(source/name)!=digest:raise ValueError('canonical source changed')
    return fingerprint(dict(kind='canonical_fixed_T2_seven_network_v1',source=manifest,
        implementation=sha(base/'canonical_parent.py'),bundle_engine=sha(base/'legacy_parent_protocol.py'),
        epochs=read(source/'source/expert_training_decisions.json'),lineage=read(source/'source/baseline_lineage.json'),
        formula='P=round10(.5*M+.25*E927_upstream+.25*E928);B=2*P-.5*(E927+E928);Time=.5*B+.5*mean(six experts)',
        hyperparameters_historically_selected=True))

def audit():
    old=read(OLD/'world_bindings.json');parents=read(OLD/'bindings.json')
    dataset_hash=read(ROOT/'data/protocol.json')['dataset_sha256']
    recipe_hash=canonical_recipe_hash()
    output={};summaries=[]
    for current_hash,worlds in old.items():
        parent=parents[current_hash];meta_path=ROOT/'data/parents_w07'/parent['fold']/'metadata.json';meta=read(meta_path)
        prefix='selection_train_oof/' if parent['stage']=='selection' else 'outer_train_oof/'
        traces=[t for t in meta['fit_trace'] if t['stage'].startswith(prefix)]
        if len(worlds)!=3 or len(traces)!=3:raise ValueError('exactly3 worlds required')
        current=set(traces[0]['fit_idx'])|set(traces[0]['eval_idx'])
        coverage={r:0 for r in current};corrected=[]
        for number,w in enumerate(worlds):
            trace=next(t for t in traces if t['fit_idx']==w['teacher_fit_idx'] and t['eval_idx']==w['teacher_hold_idx'])
            tr,hold=w['teacher_fit_idx'],w['teacher_hold_idx'];detail=trace['detail']
            if set(tr)&set(hold) or set(tr)|set(hold)!=current or len(set(tr))!=len(tr) or len(set(hold))!=len(hold):
                raise ValueError('teacher/calibration partition')
            for r in hold:coverage[r]+=1
            if detail['calibration_fit_idx']!=tr or detail['full_data_calibration_used'] or detail['calibration_shift_minutes']!=w['shift']:
                raise ValueError('original teacher shift calibration provenance')
            innercoverage={r:0 for r in tr}
            for c in detail['calibration_trace']:
                fit,ev=set(c['fit_idx']),set(c['eval_idx'])
                if fit&ev or fit|ev!=set(tr) or (fit|ev)&set(hold):raise ValueError('shift calibration excluded-row violation')
                for r in ev:innercoverage[r]+=1
                cm=c['detail']['canonical_fit']
                if not cm['fit_labels_only'] or cm['query_target_fields'] or cm['fitted_full_data_model_loaded']:
                    raise ValueError('shift calibration canonical labels')
                inner_identity=fingerprint(dict(fit=c['fit_idx'],query=c['eval_idx'],dataset=dataset_hash,recipe=recipe_hash))
                if cm['identity']!=inner_identity:raise ValueError('shift calibration row/recipe identity')
                for member in c['detail']['members']:
                    if member['fit_idx']!=c['fit_idx'] or member['evaluation_labels_used']:
                        raise ValueError('shift calibration neural member label scope')
            if set(innercoverage.values())!={1}:raise ValueError('shift calibration coverage')
            cm=detail['outer_fit']['canonical_fit']
            identity=fingerprint(dict(fit=tr,query=hold,dataset=dataset_hash,recipe=recipe_hash))
            if cm['identity']!=identity or w['identity']!=identity:raise ValueError('canonical row/recipe identity')
            fit_path=pathlib.Path(w['canonical_models']).parent/'FIT.json';fit=read(fit_path)
            if sha(fit_path)!=w['fit_metadata_sha256'] or fit!=cm:raise ValueError('FIT metadata not original trace')
            if fit['train_rows']!=len(tr) or fit['eval_rows']!=len(hold) or not fit['fit_labels_only'] or fit['query_target_fields'] or fit['fitted_full_data_model_loaded']:
                raise ValueError('canonical teacher label scope')
            manifest=pathlib.Path(w['canonical_models'])/'ARTIFACT_MANIFEST.json'
            if sha(manifest)!=fit['models_manifest_sha256']:raise ValueError('model manifest changed')
            for name,digest in read(manifest)['models'].items():
                if sha(pathlib.Path(w['canonical_models'])/name)!=digest:raise ValueError('canonical immutable model hash')
            provenance=[]
            for e in w['entries']:
                if sha(e['path'])!=e['sha256'] or sha(e['source'])!=e['source_sha256']:raise ValueError('world source/checkpoint hash')
                q=e['member']
                if 'rebuilt_job' in q:
                    member=next(m for m in detail['outer_fit']['members'] if m['job']['id']==q['rebuilt_job'])
                    path=H/'cache/w07_members'/member['identity'][:24]/'MODEL.json';info=read(path)
                    if info['fit_idx']!=tr or info['job']!=parent['raw_recipe']['jobs'][q['rebuilt_job']] or info['evaluation_labels_used']:
                        raise ValueError('member teacher rows/recipe/labels')
                    if info['weights_sha256']!=e['sha256'] or info['source_sha256']!=e['source_sha256']:
                        raise ValueError('member immutable original provenance')
                    identity_m=fingerprint(dict(job=info['job'],fit_indices=tr,data=dataset_hash,source=info['source_sha256']))
                    if identity_m!=info['identity'] or identity_m!=member['identity']:raise ValueError('member row/recipe identity')
                    provenance.append(dict(path=str(path),sha256=sha(path),member_index=q['index']))
            corrected.append({**w,'fit_hash':ih(tr),'calibration_fit_hash':ih(detail['calibration_fit_idx']),
                'query_hash':ih(hold),'current_query_hash':parent['query_hash'],
                'current_fit_hash':current_hash,'teacher_fit_hash':ih(tr),'correction_calibration_hash':ih(hold),
                'correction_calibration_idx':hold,'world_ordinal':number,'original_inherited_fit_hash':w['fit_hash'],
                'original_inherited_calibration_fit_hash':w['calibration_fit_hash'],
                'verified_provenance':dict(parent_metadata_path=str(meta_path),parent_metadata_sha256=sha(meta_path),
                    trace_stage=trace['stage'],teacher_shift_calibration_rows_sha256=ih(detail['calibration_fit_idx']),
                    teacher_shift_calibration_trace_sha256=fingerprint(detail['calibration_trace']),
                    original_fit_metadata_path=str(fit_path),original_fit_metadata_sha256=sha(fit_path),
                    original_model_manifest_path=str(manifest),original_model_manifest_sha256=sha(manifest),
                    member_metadata=provenance,canonical_recipe_hash=recipe_hash,dataset_sha256=dataset_hash)})
            summaries.append(dict(current_fit_hash=current_hash,fold=parent['fold'],stage=parent['stage'],world=number,
                teacher_rows=len(tr),held_calibration_rows=len(hold),teacher_hash=ih(tr),held_hash=ih(hold),
                original_shift=w['shift'],shift_fit_rows_are_teacher_only=True,identity_recomputed=True))
        if ih(next(t['detail']['calibration_fit_idx'] for t in meta['fit_trace'] if t['stage']==('selection_valid' if parent['stage']=='selection' else 'outer_valid')))!=current_hash:
            raise ValueError('full currentfit trace order hash')
        if set(coverage.values())!={1}:raise ValueError('world held-block coverage exactlyonce')
        output[current_hash]=corrected
    (HERE/'validated_world_bindings.json').write_text(json.dumps(output,indent=2)+'\n',encoding='utf-8')
    sources=[OLD/'world_decoder.py',OLD/'prepare.py',OLD/'world_bindings.json',OLD/'bindings.json',
        ROOT/'reviews/B12_TEACHER_WORLD_ROOT_RESULTS.json',ROOT/'proposals/B12_complete_teacher_world_serving.json',H/'baseline_protocol.py']
    report=dict(status='METADATA_SOURCE_HASH_AUDIT_PASS_NO_MODEL_DATA_LOAD',worlds=summaries,
        validated_bindings_sha256=sha(HERE/'validated_world_bindings.json'),source_bindings=[dict(path=str(p),sha256=sha(p)) for p in sources],
        checkpoint_bytes_hashed_only=True,torch_imported=False,raw_data_read=False,
        historical_claim='B12 shared798 semantic raw22/log19 OOF learner and world-average serving completed; not separate per-world BODY-JVP held-block coefficients.',
        completed_results=[])
    for path in sorted((ROOT/'results').glob('WORLD_I*.json')):
        result=read(path)
        report['completed_results'].append(dict(path=str(path),sha256=sha(path),status=result['status'],job_id=result['job_id'],source_hash=result['source_hash']))
    (HERE/'AUDIT_REPORT.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status=report['status'],world_count=len(summaries))))

if __name__=='__main__':audit()
