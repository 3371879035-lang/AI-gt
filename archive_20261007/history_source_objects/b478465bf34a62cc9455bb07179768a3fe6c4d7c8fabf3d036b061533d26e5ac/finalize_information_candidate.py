"""No numerical modules, fitting, or labels: final export and historical-content audit."""
from pathlib import Path
import hashlib,json,zipfile,io,csv,math,base64,struct,datetime
R=Path(__file__).resolve().parents[1];S=R/'releases/information_candidate'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text('utf-8-sig'))
def put(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8')
def rows(raw):return list(csv.reader(io.StringIO(raw.decode('utf-8-sig'))))
def numeric_digest(a):
    h=hashlib.sha256()
    for row in a[1:]:h.update(row[0].encode());h.update(struct.pack('<dd',float(row[1]),float(row[2])))
    return h.hexdigest()
cold=read(S/'COLD_VERIFICATION.json');ref=read(S/'REFERENCE_COLD_VERIFICATION.json')
assert cold['rows']==322 and ref['all_322_reference_rows_reproduce_archived_E235_at_original_10_decimal_serialization']
assert sha(S/'model.joblib')==read(S/'FULL_REFIT.json')['model_sha256']
assert sha(S/'package/result.csv')==cold['csv_sha256']
package=S/'package/求放过_bf_tap_predict_round2.zip'
assert sha(package)==cold['zip_sha256']
with zipfile.ZipFile(package) as z:
    assert z.namelist()==['result.csv'] and z.testzip() is None
    raw=z.read('result.csv')
assert raw==(S/'package/result.csv').read_bytes()
a=rows(raw);assert len(a)==323 and len({v[0] for v in a[1:]})==322
assert a[0]==['sample_id','pred_tap_iron','pred_tap_time_len']
assert all(len(v)==3 and all(math.isfinite(float(x)) and float(x)>0 for x in v[1:]) for v in a[1:])
nd=numeric_digest(a)
H=Path(r'D:\AI+钢铁2\research\20261003_complete_history\COMPLETE_SUBMITTED_HISTORY.json')
history=read(H);audited=[];unavailable=[]
for event in history['events']:
    candidates=[event.get('artifact') or {},event.get('checked_artifact') or {}]+(event.get('artifact_alternatives') or [])
    verified=None
    for artifact in candidates:
        path=artifact.get('artifact_path') or artifact.get('path')
        if not path or not Path(path).is_file():continue
        p=Path(path)
        representation=artifact.get('representation') or ('zip' if p.suffix.lower()=='.zip' else 'csv' if p.suffix.lower()=='.csv' else '')
        source_hash=artifact.get('source_file_sha256') or artifact.get('zip_sha256' if representation=='zip' else 'csv_sha256' if representation=='csv' else '')
        if not source_hash or sha(p)!=source_hash:continue
        try:
            if representation=='csv':data=p.read_bytes()
            elif representation in ('zip','base64_archived_zip_decoded_in_memory'):
                content=p.read_bytes()
                if representation.startswith('base64'):content=base64.b64decode(b''.join(content.split()),validate=True)
                with zipfile.ZipFile(io.BytesIO(content)) as z:data=z.read('result.csv')
            else:continue
            digest=hashlib.sha256(data).hexdigest()
            if digest!=artifact.get('csv_sha256'):continue
            old=rows(data)
            assert digest!=cold['csv_sha256'] and numeric_digest(old)!=nd,'Duplicate historically submitted prediction content'
            verified=dict(candidate=event['candidate'],source_path=path,source_sha256=sha(p),csv_sha256=digest,numeric_digest=numeric_digest(old));break
        except (ValueError,KeyError,zipfile.BadZipFile):continue
    if verified:audited.append(verified)
    else:unavailable.append(dict(candidate=event['candidate'],binding_level=event.get('binding_level')))
put(S/'HISTORY_CONTENT_DEDUP_PARTIAL.json',dict(actual_content_verified_records=len(audited),unavailable_or_ambiguous=unavailable,representations=sorted({str(q.get('representation')) for e in history['events'] for q in ([e.get('artifact') or {}]+(e.get('artifact_alternatives') or []))})))
assert len(audited)>=41
put(S/'HISTORY_CONTENT_DEDUP.json',dict(archive_sha256=sha(H),recovered_scored_records=len(history['events']),actual_content_verified_records=len(audited),no_csv_or_numeric_duplicate_among_verified=True,verified=audited,unavailable_or_ambiguous=unavailable,complete_official_account_export=False,new_csv_numeric_digest=nd))
K=Path(r'D:\AI+钢铁2\research\20261002_until22\user_requested_E235\MODEL_REPRODUCTION')
with zipfile.ZipFile(K.parent/'package/求放过_bf_tap_predict_round2.zip') as z:old=rows(z.read('result.csv'))
assert all(v[:2]==o[:2] for v,o in zip(a[1:],old[1:]))
changes=[float(v[2])-float(o[2]) for v,o in zip(a[1:],old[1:])]
decision=read(S/'MODEL_DECISION.json')['predeclared_receipt_decisions']
put(S/'FINAL_REVIEW.json',dict(status='ROOT_VERIFIED_ONE_MANUAL_INFORMATION_CANDIDATE_READY',candidate=cold['candidate'],package=str(package),zip_sha256=sha(package),csv_sha256=cold['csv_sha256'],rows=322,dataset_version='synthetic_round2_v2',training_rows=2754,completed_epochs=11,model_sha256=sha(S/'model.joblib'),reference='E235 official user-reported96.5136',reference_current_runtime_export_exact=True,Iron_export_identical=True,Time_changed_rows=sum(x!=0 for x in changes),Time_export_meanAbs_change_min=sum(abs(x) for x in changes)/322,Time_export_maxAbs_change_min=max(abs(x) for x in changes),scoring_gain_estimate=None,official_score=None,actual_content_deduplicated_records=len(audited),unknown_or_ambiguous_history_records=unavailable,single_changed_training_mechanism='SAM perturbation radius.05 to0, same intended initializers/graph/data/seed/minibatch optimizer-update clock11; gradient evaluations2 to1 are part of intervention',original_fullfit_training_not_replayed=True,current_reference_serving_reproduces_archived_CSV=True,predeclared_decisions=decision,causal_scope='Conditional effect of this finite update mechanism on the same V2 evaluation population. Not a unique root cause, universal SAM effect, significance claim or guaranteed information if practically indistinguishable.',query_labels_used=False,official_feedback_used_for_fit=False,automatic_submit=False,export_v1_failure='raw binary Iron versus10decimal serialization; max roundtrip5.0022e-11t. v1 source retained, zero-fit verification repaired; predictions not manually edited',time=datetime.datetime.now(datetime.timezone.utc).isoformat()))
(S/'READ_ME.txt').write_text('IC01：E235同起点同结构11轮，关闭SAM权重扰动。\n提交位置：package/求放过_bf_tap_predict_round2.zip\n322行复赛V2；铁量与E235提交CSV完全相同。新分数未知。\n用途：判断下一轮强父联合训练是否继续保留SAM更新；不是保证涨分或唯一根因诊断。\n参照已提交E23596.5136：明显好于96.5146，用普通梯度作为后续结构对照；明显差于96.5126，保留SAM对照；中间范围保留无法区分，不再花票扫radius/epoch，转向本地机制测量。阈值是预先的操作相关性标准，不是显著性检验。\n所有具体绑定与限制见FINAL_REVIEW.json和PREDECLARED_PROTOCOL.json。仅用户人工提交。\n','utf-8')
print(json.dumps(dict(package=str(package),sha256=sha(package),dedup_records=len(audited),unknown=len(unavailable),Time_changed_rows=sum(x!=0 for x in changes)),ensure_ascii=False))
