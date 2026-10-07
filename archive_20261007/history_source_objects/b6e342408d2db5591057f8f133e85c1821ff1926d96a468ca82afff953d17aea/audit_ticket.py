"""Read-only existing package/source audit. No model imports, fits, exports or uploads."""
import pathlib,json,hashlib,zipfile,csv,io,decimal,ast
P=pathlib.Path(__file__).resolve().parent;OLD=pathlib.Path('D:/AI+钢铁2/research/20261002_until22')
def sha(p):
    d=hashlib.sha256()
    with p.open('rb') as f:
        while True:
            b=f.read(1024*1024)
            if not b:break
            d.update(b)
    return d.hexdigest()
def hashvalues(values):return hashlib.sha256(json.dumps(values,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
packages=dict(E235=OLD/'user_requested_E235/package/求放过_bf_tap_predict_round2.zip',E217=OLD/'user_requested_more_candidates/packages/E217_CorrectedPooledControl/求放过_bf_tap_predict_round2.zip',E215=OLD/'user_requested_more_candidates/packages/E215_IndividualExpertSupervision/求放过_bf_tap_predict_round2.zip',known_parent=pathlib.Path('D:/AI+钢铁2/baseline_96p513/submitted_96p513.zip'))
rows={};records={}
for key,p in packages.items():
    with zipfile.ZipFile(p) as z:
        if z.namelist()!=['result.csv'] or z.testzip() is not None:raise ValueError('Package format')
        raw=z.read('result.csv');reader=csv.DictReader(io.StringIO(raw.decode('utf-8-sig')));r=list(reader);fields=reader.fieldnames
    if len(fields)!=3 or len(r)!=322:raise ValueError('Expected canonical three output columns/322rows')
    ids=[q[fields[0]] for q in r]
    if len(set(ids))!=322:raise ValueError('Duplicate output IDs')
    numeric=[[decimal.Decimal(q[c]) for q in r] for c in fields[1:]]
    if any(not v.is_finite() or v<=0 for column in numeric for v in column):raise ValueError('Output validity')
    rows[key]=(ids,numeric)
    records[key]=dict(path=str(p),zip_sha256=sha(p),csv_sha256=hashlib.sha256(raw).hexdigest(),rows=322,headers=fields,id_order_sha256=hashvalues(ids),numeric_column_sha256=[hashvalues([str(v.normalize()) for v in column]) for column in numeric],predictions_or_rows_published=False)
comparisons={}
for key in ('E217','E215','known_parent'):
    ids,cols=rows[key];bi,bc=rows['E235'];same=ids==bi
    comparisons[key+'_vs_E235']=dict(id_order_equal=same,Iron_numeric_exact=cols[0]==bc[0],Time_numeric_exact=cols[1]==bc[1],Time_mean_abs_difference_min=float(sum(abs(a-b) for a,b in zip(cols[1],bc[1]))/322) if same else None)
sources=[OLD/'OFFICIAL_RECEIPTS_20261003.json',pathlib.Path('D:/AI+钢铁2/baseline_96p513/AUDIT.json')]
for kitname in ('user_requested_E235','user_requested_more_candidates'):
    kit=OLD/kitname/'MODEL_REPRODUCTION'
    names=('E235_ARTIFACT_MANIFEST.json','DEPLOYMENT_FREEZE.json','run_requested_e235.py','export_requested_e235.py','warm_sharpness.py') if kitname=='user_requested_E235' else ('MORE_ARTIFACT_MANIFEST.json','MORE_DEPLOYMENT_FREEZE.json','run_requested_more.py','export_requested_more.py','member_objective.py','evidence/E215_IndividualExpertSupervision_FULL_REFIT.json','evidence/E217_CorrectedPooledControl_FULL_REFIT.json')
    sources += [kit/n for n in names]
    mf=kit/('E235_ARTIFACT_MANIFEST.json' if kitname=='user_requested_E235' else 'MORE_ARTIFACT_MANIFEST.json');entries=json.loads(mf.read_text('utf-8'));checks=[]
    for name,digest in entries.items():
        actual=sha(kit/name)
        if actual!=digest:raise ValueError('Artifact drift '+name)
        checks.append(dict(path=name,sha256=actual))
    records[kitname+'_manifest']=dict(path=str(mf),sha256=sha(mf),checked_entries=len(checks),all_bytes_match=True,weights_loaded=False)
for tag in ('E235_WarmExpertSharpness','E217_CorrectedPooledControl','E215_IndividualExpertSupervision'):
    sources+=list((OLD/'jobs').glob(tag+'__dev*.json'))+list((OLD/'results').glob(tag+'__dev*.json'))
bindings=[];local={}
for f in sources:
    text=f.read_text('utf-8-sig')
    if f.suffix=='.py':ast.parse(text)
    else:
        obj=json.loads(text)
        if f.parent.name=='results':local[f.stem]=dict(status=obj['status'],local_score_delta=obj.get('score_delta_vs_same_local_parent'),selected_settings=obj.get('selected_settings'),source_hash=obj.get('source_hash'))
    bindings.append(dict(path=str(f),sha256=sha(f),bytes_read=f.stat().st_size))
report=dict(status='READ_ONLY_EXISTING_PACKAGE_ANALYSIS',packages=records,package_comparisons=comparisons,local_completed_results=local,source_bindings=bindings,official_receipts_archive=json.loads((OLD/'OFFICIAL_RECEIPTS_20261003.json').read_text('utf-8')),fits=0,model_loads=0,predictions_mutated=False,labels_decoded=False,automatic_upload=False,answer_hash_not_prediction_hash=True)
(P/'PROVENANCE.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),'utf-8')
print(json.dumps(dict(packages={k:records[k] for k in packages},comparisons=comparisons,local=local,model_loads=0,fits=0),ensure_ascii=False,indent=2))
