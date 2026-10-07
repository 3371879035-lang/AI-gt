"""Prepare immutable hard-graph contracts after actual audited extraction.
No training, SSH, query truth, redrawing random graphs, or frozen-source changes.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import itertools
import json
import shutil
import tarfile

ROOT = Path(__file__).resolve().parent.parent
REGISTRY_SHA256 = '256793fb38ea7b12bfa23342827499a3bf7272bfec0ec82b762afdad995de236'
FIT_SHA256 = '55fab0509c3a4c274cf17e7256214d2341d976c45e72aa8cf08134f199ff98fd'
QUERY_SHA256 = '1354a97eed2e62f5931e6f8b92535d5500bf15a41510b8616ec0f17c161b0f33'
POINTS = [0,10,25,50,100,200,350,500,750,1000,1500,2000]
PAIRS = tuple(itertools.combinations(range(21),2))
OP = 'pair_mlp_2_20_20_1_relu'


def require(value, message):
    if not value: raise ValueError(message)


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def ref(p): return {'path':str(Path(p).resolve()), 'sha256':sha(p)}


def write_new(p,obj):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    data=(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf-8')
    if p.exists():
        require(p.read_bytes()==data, 'Refuse differing overwrite: '+str(p))
    else:
        with p.open('xb') as f: f.write(data)


def resolve_bound(root,r):
    require(isinstance(r,dict) and 'path' in r and 'sha256' in r,'Bound artifact')
    value=Path(r['path'])
    candidates=[value] if value.is_absolute() else [root/'remote_results'/value,root/value]
    for p in candidates:
        p=p.resolve(); require(p.is_relative_to(root.resolve()),'Evidence outside NAS root')
        if p.is_file() and sha(p)==r['sha256']: return p
    raise ValueError('Missing or hash-mismatched evidence: '+str(r['path']))


def signature(g,names=None):
    require(g.get('quota')==[1,3] and isinstance(g.get('edges'),list) and len(g['edges'])==4,'Exact hard quota')
    rows=[]
    for e in g['edges']:
        t,k=e.get('target'),e.get('pair_id')
        require(type(t) is int and t in (0,1) and type(k) is int and 0<=k<210,'Legal integer edge')
        require(e.get('fields')==list(PAIRS[k]) and e.get('operator',OP)==OP,'Pair/operator binding')
        if names is not None: require(e.get('feature_names')==[names[j] for j in PAIRS[k]],'Exact FIT field names')
        rows.append((t,k,OP))
    require(len(set(rows))==4 and [sum(r[0]==t for r in rows) for t in (0,1)]==[1,3],'Unique target-specific topology')
    return tuple(sorted(rows))


def extraction(root,arm,path,freeze_hash,names):
    """Validate either original-search or exact-state-continuation extraction."""
    path=Path(path).resolve(); require(path.is_relative_to(root.resolve()),'Extraction receipt belongs to NAS root')
    x=read(path); schema=x.get('schema')
    require(x.get('pass') is True and x.get('scientific_updates')==0 and x.get('all_state_unchanged',True) is True,'Read-only extraction')
    require(x.get('query_features_read') is False and x.get('query_truth_present') is False,'No query in architecture selection')
    gp=resolve_bound(root,x['graph']); graph=read(gp); signature(graph,names)
    require(len(graph.get('removal_delta',[]))==2 and all(len(v)==210 for v in graph['removal_delta']),'Full420 extraction risks')
    require(graph.get('fresh_retraining_required',True) is True,'Fresh training required')
    if schema=='continued_hard_graph_extraction_v1':
        cp=resolve_bound(root,x['source_contract']); contract=read(cp)
        require(contract.get('schema')=='NAS_search_continuation_contract_v1' and contract.get('arm')==arm,'Continuation contract identity')
        require(contract.get('from_step')==500 and contract.get('to_step')==2000,'Continuation bounds')
        require(contract.get('controller_sha256')==x['continuation_controller_sha256'],'Continuation controller binding')
        ap=resolve_bound(root,x['source_audit']); rp=resolve_bound(root,x['source_report']); dp=resolve_bound(root,x['decision'])
        audit=read(ap); report=read(rp); decision=read(dp)
        require(x.get('freeze_sha256')==contract['parent_freeze']['sha256'],'Continuation parent freeze')
        require(audit.get('pass') is True and audit.get('completed_report_sha256')==sha(rp),'Continuation audit binds report')
        require(report.get('status')=='COMPLETED' and report.get('kind')=='search_continuation' and report.get('arm')==arm,'Continuation report identity')
        require(report.get('contract_sha256')==sha(cp) and report.get('query_truth_present') is False and report.get('query_features_read') is False,'Continuation report scope')
        require(decision.get('action')=='EXTRACT_HARD_GRAPH' and decision.get('arm')==arm,'Actual extraction decision')
        require(decision.get('source_contract')==x['source_contract'] and decision.get('audit_report')==x['source_audit'],'Decision binds continuation')
        step=int(x['actual_endpoint_step']); require(step in contract['checkpoints'] and decision.get('step')==step,'Selected continued endpoint')
        point=next((r for r in report['evaluations'] if r['step']==step),None); row=next((r for r in audit['rows'] if r['step']==step),None)
        require(point is not None and row is not None and row.get('checkpoint_sha256')==point['checkpoint']['sha256'],'Selected continuation point')
        require(all(row.get(k) is True for k in ['saved_decode_exact','all_model_optimizer_RNG_restore_exact','all_state_unchanged','metrics_exact']),'Continuation saved audit flags')
        cpref=resolve_bound(root,point['checkpoint']); require(sha(cpref)==row['checkpoint_sha256'],'Continuation checkpoint hash')
        aref=resolve_bound(root,point['A_prediction']); bref=resolve_bound(root,point['B_prediction'])
        require(row['A_prediction_sha256']==sha(aref) and row['B_prediction_sha256']==sha(bref),'Continuation A/B saved hashes')
        evp=rp.parent/'EVENTS.jsonl';require(evp.is_file() and sha(evp)==report['events_sha256'],'Continuation event hash')
        evidence={'extraction':ref(path),'graph':ref(gp),'decision':ref(dp),'source_audit':ref(ap),'source_report':ref(rp),'source_contract':ref(cp),'source_checkpoint':ref(cpref),'source_A_prediction':ref(aref),'source_B_prediction':ref(bref),'source_events':ref(evp),'selected_step':step,'continued':True}
        return graph,evidence
    require(schema in ('hard_interaction_graph_extraction_v1',None),'Original extraction schema')
    require(x.get('freeze_sha256')==freeze_hash,'Original search freeze binding')
    dp=resolve_bound(root,x['decision']); ap=resolve_bound(root,x['source_audit']); cp=resolve_bound(root,x['source_checkpoint'])
    audit=read(ap);decision=read(dp);completed_path=ap.parent/'COMPLETED.json';completed=read(completed_path)
    require(decision.get('action')=='EXTRACT_HARD_GRAPH' and decision.get('arm')==arm,'Actual selected arm decision')
    require(decision.get('step')==x.get('actual_endpoint_step') and decision['checkpoint']['sha256']==sha(cp),'Selected actual checkpoint')
    require(decision['audit_report']['sha256']==sha(ap),'Decision audit binding')
    require(audit.get('pass') is True and audit.get('freeze_sha256')==freeze_hash,'Passed original search audit')
    require(audit.get('completed_report_sha256')==sha(completed_path),'Audit binds exact original COMPLETED')
    require(audit.get('query_truth_present') is False and completed.get('query_truth_present') is False,'No query truth')
    require(completed.get('status')=='COMPLETED' and completed.get('kind')=='search' and completed.get('arm')==arm and completed.get('freeze_sha256')==freeze_hash,'Original search identity')
    step=decision['step']; rows=[r for r in audit['rows'] if r['step']==step]
    require(len(rows)==1 and rows[0]['checkpoint_sha256']==sha(cp),'Selected audit row')
    require(all(rows[0].get(k) is True for k in ['saved_decode_exact','all_model_optimizer_RNG_restore_exact','all_state_unchanged','metrics_exact']),'Selected saved-state checks')
    points=[p for p in completed['evaluations'] if p['step']==step]
    require(len(points)==1 and points[0]['checkpoint']['sha256']==sha(cp),'Selected original evaluation')
    for key in ['checkpoint','A_prediction','B_prediction']: resolve_bound(root,points[0][key])
    evp=completed_path.parent/'EVENTS.jsonl';require(sha(evp)==completed['events_sha256'],'Search events exact')
    return graph, {'extraction':ref(path),'graph':ref(gp),'decision':ref(dp),'source_audit':ref(ap),'source_checkpoint':ref(cp),'source_completed':ref(completed_path),'source_events':ref(evp),'selected_step':step,'continued':False}


def prepare(root,extraction_l,extraction_u,wall_seconds):
    root=root.resolve();method=root.parent
    require(0<wall_seconds<=3600,'Finite hard wall cap')
    original=root/'FREEZE.json'; freeze=read(original); fhash=sha(original)
    require(freeze['kind']=='search' and freeze['scope']=='repeat_f0_inner','Original search freeze')
    registry_path=root/'STATIC_RANDOM_GRAPH_REGISTRY.json'
    require(sha(registry_path)==REGISTRY_SHA256,'Already-fixed STATIC/RANDOM registry')
    registry=read(registry_path)
    require(registry['status']=='fixed_before_scientific_search_launch' and registry['seed']==742 and registry['labels_used_for_selection'] is False,'Label-free control declaration')
    for arm in ['L','U']:
        launches=[root/'launches'/f'{arm}_train.json',root/'remote_results/launches'/f'{arm}_train.json']
        found=[p for p in launches if p.exists()]
        require(found,'Need actual scientific launch receipt before hard preparation')
        for p in found: require(read(p)['time']>registry['created_unix'],'Controls must precede scientific search launch')
    for name,h in freeze['source_sha256'].items():
        require(Path(name).name==name and sha(root/'source'/name)==h,'Original frozen source identity: '+name)
    fit=method/'private_raw_packets/FIT.pt';query=method/'private_raw_packets/QUERY_FEATURES.pt'
    require(sha(fit)==FIT_SHA256==freeze['packet_sha256']['FIT.pt'],'Original FIT bytes')
    require(sha(query)==QUERY_SHA256,'Original query FEATURES bytes; no targets are loaded')
    # FIT label data is never used to choose the static/random topology.
    import torch
    packet=torch.load(fit,map_location='cpu',weights_only=False)
    names=list(packet['feature_names'])[:21]
    require(len(names)==21 and len(set(names))==21,'FIT feature schema')
    graphs={};evidence={}
    for arm,path in [('L',extraction_l),('U',extraction_u)]:
        graphs[arm+'_PT'],evidence[arm+'_PT']=extraction(root,arm,path,fhash,names)
    for arm in ['STATIC','RANDOM']:
        graphs[arm]=registry[arm];signature(graphs[arm],names)
        evidence[arm]={'fixed_before_search_registry':ref(registry_path)}
    # Validate historical fixed pair identities as names, not assumed indices.
    historical={(0,frozenset(['fuel_rate','all_quality'])),(1,frozenset(['coal_rate','all_quality'])),
                (1,frozenset(['lower_press_diff','coke_rate'])),(1,frozenset(['upper_press_diff','coke_rate']))}
    require({(e['target'],frozenset(e['feature_names'])) for e in graphs['STATIC']['edges']}==historical,'Actual historical STATIC pair recipe')
    signatures={a:signature(g,names) for a,g in graphs.items()}
    # Prefer a budget-control representative if a searched graph is identical.
    priority=['STATIC','RANDOM','L_PT','U_PT']; mapping={};groups={}
    for arm in priority:
        representative=next((a for a in groups if signatures[a]==signatures[arm]),None)
        if representative is None: representative=arm;groups[arm]=[]
        mapping[arm]=representative;groups[representative].append(arm)
    packet_dir=root/'packets';packet_dir.mkdir(exist_ok=True)
    for source in [fit,query]:
        dest=packet_dir/source.name
        if dest.exists():require(sha(dest)==sha(source),'Existing worker packet exact')
        else:shutil.copyfile(source,dest)
    plans={};created=[]
    for arm,g in graphs.items():
        gp=root/'graphs'/f'{arm}.json';write_new(gp,g);created.append(gp)
    for arm,aliases in groups.items():
        cap=2500 if any(a in ['STATIC','RANDOM'] for a in aliases) else 2000
        points=POINTS+([2500] if cap==2500 else [])
        graph_path=root/'graphs'/f'{arm}.json'
        mf={'schema':'fresh_hard_topology_train_v1','kind':'hard','scope':'repeat_f0_inner','run_id':arm,'arms':[arm],
            'config':{'seed':742,'lr_W':.001,'weight_decay':0.,'batch_size':128,'clip_W':5.,'max_updates':cap,'wall_seconds':wall_seconds},
            'checkpoints':points,'wall_seconds':wall_seconds,'graph':{'path':graph_path.relative_to(root).as_posix(),'sha256':sha(graph_path)},
            'source_sha256':freeze['source_sha256'],'sources':[{'path':'source/'+n,'sha256':h} for n,h in freeze['source_sha256'].items()],
            'packet_sha256':{'FIT.pt':FIT_SHA256,'QUERY_FEATURES.pt':QUERY_SHA256},
            'packets':{'FIT':{'path':'../private_raw_packets/FIT.pt','sha256':FIT_SHA256},'query':{'path':'../private_raw_packets/QUERY_FEATURES.pt','sha256':QUERY_SHA256}},
            'proposal_sha256':freeze['proposal_sha256'],'original_search_freeze':ref(original),'control_registry':ref(registry_path),
            'deadline_utc':freeze['deadline_utc'],'query_truth_uploaded':False,'test_uploaded':False,'automatic_continuation':False,
            'fresh_training_no_supernet_state':True,'no_training_admitted_by_this_script':True,
            'logical_aliases':aliases,'logical_caps':{a:2500 if a in ['STATIC','RANDOM'] else 2000 for a in aliases},
            'graph_sources':{a:evidence[a] for a in aliases},'prepared_by':ref(Path(__file__).resolve()),
            'audit_gate_required':'CPU and CUDA fresh-process gates for this exact hard freeze before separate Root admission',
            'scientific_claim':'Same frozen hard topology is trained once; aliases map to their exact completed2000/2500 endpoints. No additional measured result yet.'}
        mp=root/f'FREEZE_hard_{arm}.json';write_new(mp,mf);created.append(mp)
        plans[arm]={'manifest':ref(mp),'graph':ref(graph_path),'aliases':aliases,'max_updates':cap,'checkpoints':points}
    plan={'schema':'hard_topology_prepared_v1','status':'PREPARED_NOT_ADMITTED_NOT_RUNNING','original_search_freeze':ref(original),
          'control_registry':ref(registry_path),'logical_to_canonical':mapping,'runs':plans,
          'logical_graphs':{a:ref(root/'graphs'/f'{a}.json') for a in graphs},'extraction_evidence':evidence,
          'requires_separate_CPU_and_CUDA_gates':True,'scientific_updates_by_this_script':0,'query_truth_read':False,
          'source_sha256':freeze['source_sha256'],'packet_sha256':{'FIT.pt':FIT_SHA256,'QUERY_FEATURES.pt':QUERY_SHA256}}
    planpath=root/'HARD_PREPARED.json';write_new(planpath,plan)
    archive=root/'hard_private_payload.tar.gz'
    # Do not rebuild an existing archive after preparation; graph/manifest files above must already match.
    if not archive.exists():
        with tarfile.open(archive,'x:gz') as z:
            for p in created+[planpath,registry_path,packet_dir/'QUERY_FEATURES.pt']:
                z.add(p,arcname=p.relative_to(root).as_posix())
    return {'plan':ref(planpath),'private_payload':ref(archive),'runs':plans,'logical_to_canonical':mapping}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=ROOT)
    ap.add_argument('--extraction-l',type=Path)
    ap.add_argument('--extraction-u',type=Path)
    ap.add_argument('--continued-extraction-l',type=Path)
    ap.add_argument('--continued-extraction-u',type=Path)
    ap.add_argument('--wall-seconds',type=int,default=600)
    a=ap.parse_args();root=a.root.resolve()
    l=a.continued_extraction_l or a.extraction_l or root/'remote_results/extraction/L/EXTRACTION_COMPLETED.json'
    u=a.continued_extraction_u or a.extraction_u or root/'remote_results/extraction/U/EXTRACTION_COMPLETED.json'
    print(json.dumps(prepare(root,l,u,a.wall_seconds),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
