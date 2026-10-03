"""Read-only text/JSON evidence audit. Never imports foreign source or runtimes."""
from pathlib import Path
import hashlib,json,datetime,collections
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DS=Path(r'D:\AI+钢铁1')
CLOUD=Path(r'C:\Users\huani\Desktop\AI+钢铁云')
BASE=CLOUD/'02_研究工程/cloud_steel_high_upside_20261001'
paths=[ROOT/'CURRENT_STATE.json']
paths += [DS/'driver'/n for n in ['dream_engine_v31.py','dream_engine_v4.py','dream_v5_struct.py','dream_holdout.py','dream_bag_holdout.py','dream_oof_engine.py','distribution_x.py','transductive_test.py','verify_compl.py','build_compl.py']]
paths += [DS/n for n in ['FINAL_20261002.md','RETRAINPOOL_20261003.md','RECEIPTS.md','CLOUD_ARCHIVE_REVIEW_20261003.md']]
for sub,names in [('dream_rsi_v3',['ledger31.jsonl','holdout.json','bag.log','oof.log','run34.log']),('dream_rsi_v4',['ledger.jsonl','build.log']),('dream_rsi_v5',['struct_axis.json','verify_compl.log'])]:
    paths += [DS/'research'/sub/n for n in names]
paths += [CLOUD/'00_说明与校验/归档范围说明_最终99包.json',CLOUD/'05_来源与校验/本地接收核验_20261002.json']
for sub in ['composed_spline_edges','masked_representation']:
    folder=BASE/sub
    paths += [p for p in folder.rglob('*') if p.is_file() and p.suffix in ['.py','.json','.md'] and 'engineering_failure' not in str(p)]
episode=BASE/'table_episode_learner_20261002'
paths += [p for p in episode.rglob('*') if p.is_file() and p.suffix in ['.py','.json','.md'] and ('sealed_readout_8000' in str(p) or p.parent==episode)]
for name in ['CUBIC_EDGE_FUNCTION_INDEPENDENT_SOURCE_REVIEW.json','CROSS_TARGET_EXCHANGE_INDEPENDENT_SOURCE_REVIEW.json','ADAPTIVE_HINGE_ROOT_ENGINEERING_RESULT_REVIEW.json','SYMBOLIC_TOPOLOGY_ROOT_ENGINEERING_RESULT_REVIEW.json','LEAF_COMPETITION_ROOT_ENGINEERING_RESULT_REVIEW.json']:
    paths.append(ROOT/'reviews'/name)
paths += [ROOT/'model_dream/after_symbolic_topology_feedback/main.py',ROOT/'model_dream/after_hinge_broader_search/corruption_origin.py']
bindings=[];documents={};missing=[]
for p in sorted(set(paths),key=str):
    if not p.is_file():missing.append(str(p));continue
    b=p.read_bytes();text=b.decode('utf-8-sig');s=p.stat()
    bindings.append({'path':str(p),'sha256':hashlib.sha256(b).hexdigest(),'bytes':len(b),'mtime_utc':datetime.datetime.fromtimestamp(s.st_mtime,datetime.timezone.utc).isoformat()})
    if p.suffix=='.json':documents[str(p)]=json.loads(text)
    elif p.suffix=='.jsonl':documents[str(p)]=[json.loads(l) for l in text.splitlines() if l.strip()]
curve_inventory=[]
def walk(v,path,key=''):
    if isinstance(v,dict):
        for k,x in v.items():
            if isinstance(x,list) and ('curve' in k.lower() or 'trace' in k.lower() or 'trajectory' in k.lower()):
                curve_inventory.append({'path':path,'key':key+'/'+k,'rows':len(x),'first':x[0] if x else None,'last':x[-1] if x else None})
            walk(x,path,key+'/'+k)
    elif isinstance(v,list):
        for i,x in enumerate(v):walk(x,path,key+'/'+str(i))
for p,d in documents.items():walk(d,p)
ledgers=[]
for p,d in documents.items():
    if p.endswith('.jsonl'):
        good=[r for r in d if r.get('status','ok')=='ok' and 'reward' in r]
        ledgers.append({'path':p,'records':len(d),'statuses':dict(collections.Counter(r.get('status','unrecorded') for r in d)),'best':min(good,key=lambda r:r['reward']) if good else None})
report={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'scope':'TEXT_AND_JSON_ONLY_READONLY_FOREIGN_AUDIT','foreign_model_imports':False,'training_or_process_launch':False,'model_deserialization':False,'raw_csv_or_npz_labels_read':False,'bindings_are_current_snapshot_not_proof_of_trial_executed_source':True,'missing':missing,'ledgers':ledgers,'curve_inventory':curve_inventory,'cloud_episode_child_directories':sorted(p.name for p in episode.iterdir() if p.is_dir()),'cloud_spline_summary':documents.get(str(BASE/'composed_spline_edges/reports/summary.json')),'cloud_masked_summary':documents.get(str(BASE/'masked_representation/summary.json')),'deepseek_struct_axis':documents.get(str(DS/'research/dream_rsi_v5/struct_axis.json'))}
(HERE/'EVIDENCE_BINDINGS.json').write_text(json.dumps(bindings,ensure_ascii=False,indent=2),encoding='utf-8')
(HERE/'AUDIT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'bound_files':len(bindings),'missing':missing,'curve_records':len(curve_inventory),'ledgers':[{'path':r['path'],'records':r['records'],'best_op':(r['best'] or {}).get('op')} for r in ledgers]},ensure_ascii=False))
