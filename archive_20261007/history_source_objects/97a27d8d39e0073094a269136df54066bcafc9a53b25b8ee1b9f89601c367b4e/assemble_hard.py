"""Bridge an existing completed hard NAS saved audit to local_score.py.
Only validates and maps already audited evidence; performs no model decoding,
training, query-label loading, remote action, or audit-result fabrication.
"""
from pathlib import Path
import argparse
import json
from prepare_hard import sha, read, ref, require, write_new, signature, resolve_bound, POINTS

ROOT=Path(__file__).resolve().parent.parent


def assemble(root,logical_arm,planpath=None):
    root=root.resolve();method=root.parent
    planpath=(planpath or root/'HARD_PREPARED.json').resolve();plan=read(planpath)
    require(plan.get('schema')=='hard_topology_prepared_v1','Declared preparation contract')
    require(logical_arm in ['L_PT','U_PT','STATIC','RANDOM'],'Logical hard arm')
    canonical=plan['logical_to_canonical'][logical_arm]; runplan=plan['runs'][canonical]
    mp=resolve_bound(root,runplan['manifest']);freeze=read(mp);fhash=sha(mp)
    require(freeze.get('kind')=='hard' and freeze.get('run_id')==canonical,'Exact canonical hard freeze')
    require(logical_arm in freeze['logical_aliases'],'Explicit deduplicated mapping')
    logical_cap=freeze['logical_caps'][logical_arm]
    expected_points=POINTS+([2500] if logical_cap==2500 else [])
    require(logical_cap==(2500 if logical_arm in ['STATIC','RANDOM'] else 2000),'Predeclared logical budget')
    graph=read(resolve_bound(root,freeze['graph']))
    logical_graph_path=resolve_bound(root,plan['logical_graphs'][logical_arm])
    require(signature(graph)==signature(read(logical_graph_path)),'Dedup graph function exactly identical')
    for name,h in freeze['source_sha256'].items():
        require(Path(name).name==name and sha(root/'source'/name)==h,'Original source hash: '+name)
    original=resolve_bound(root,freeze['original_search_freeze'])
    require(read(original)['source_sha256']==freeze['source_sha256'],'Hard run uses original frozen NAS sources')
    directory=root/'remote_results/runs'/canonical
    require(not list(directory.glob('*FAILED.json')) and not list(directory.glob('*SUSPENDED.json')),'No unresolved failed/suspended canonical run')
    cp=directory/'COMPLETED.json';ap=directory/'AUDIT_COMPLETED.json'
    report=read(cp); audit=read(ap)
    require(report.get('status')=='COMPLETED' and report.get('kind')=='hard' and report.get('arm')==canonical,'Completed hard worker identity')
    require(report.get('freeze_sha256')==fhash and audit.get('freeze_sha256')==fhash,'Exact immutable hard manifest')
    require(report.get('query_truth_present') is False and audit.get('query_truth_present') is False,'No remote query truth')
    require(report.get('query_features_read') is True and audit.get('query_features_read') is True,'Expected features-only hard decode role')
    require(audit.get('pass') is True and audit.get('completed_report_sha256')==sha(cp),'Original independent audit binds exact COMPLETED report')
    require(audit.get('scientific_retraining_updates')==0 and audit.get('events_hash_exact') is True,'Original saved audit protocol')
    require(report['science_updates']==freeze['checkpoints'][-1]==runplan['max_updates'],'Full finite canonical budget complete')
    points=report['evaluations'];require([r['step'] for r in points]==freeze['checkpoints'],'Every frozen saved point complete')
    require(len({r['name'] for r in points})==len(points),'Unique complete point names')
    audited={r['name']:r for r in audit['rows']}
    require(len(audited)==len(audit['rows']) and set(audited)=={r['name'] for r in points},'Audit exactly covers all original points')
    events_path=directory/'EVENTS.jsonl';require(sha(events_path)==report['events_sha256'],'Original event log bytes')
    events=[json.loads(line) for line in events_path.read_text(encoding='utf-8').splitlines()]
    require([e['step'] for e in events]==list(range(1,report['science_updates']+1)),'Actual contiguous update log')
    artifacts={}
    def add(p,role):
        p=Path(p).resolve();require(p.is_file() and p.is_relative_to(method.resolve()),'Artifact stays in isolated method: '+str(p))
        item={**ref(p),'role':role}
        if p in artifacts:
            require(artifacts[p]['sha256']==item['sha256'],'Same artifact hash')
            require(artifacts[p]['role']==role or role!='source','No source-role ambiguity')
        else:artifacts[p]=item
        return {'path':item['path'],'sha256':item['sha256']}
    # Freeze sources are NAS-root relative and packets point to the unchanged
    # method private_raw_packets. Worker loading uses its own ROOT/packets hashes.
    for r in freeze['sources']:
        source_path=(root/r['path']).resolve()
        require(source_path.is_relative_to(root/'source') and sha(source_path)==r['sha256'],'Frozen local source binding')
        add(source_path,'source')
    require({Path(r['path']).name:r['sha256'] for r in freeze['sources']}==freeze['source_sha256'],'Exact source set')
    freeze_ref=add(mp,'freeze');add(original,'original_search_freeze')
    original_audit_ref=add(ap,'original_saved_decoder_audit');completed_ref=add(cp,'original_worker_completion')
    add(events_path,'training_events');add(resolve_bound(root,freeze['graph']),'hard_graph')
    add(logical_graph_path,'logical_hard_graph');add(planpath,'prepared_mapping')
    add(resolve_bound(root,freeze['control_registry']),'presearch_control_registry')
    for role,r in freeze['packets'].items():
        packet_path=(root/r['path']).resolve()
        require(packet_path.is_relative_to(method/'private_raw_packets') and sha(packet_path)==r['sha256'],'Frozen original packet hash')
        add(packet_path,'packet_'+role)
    def add_provenance(obj):
        if isinstance(obj,dict):
            if 'path' in obj and 'sha256' in obj:
                add(resolve_bound(root,obj),'architecture_provenance')
            else:
                for v in obj.values():add_provenance(v)
        elif isinstance(obj,list):
            for v in obj:add_provenance(v)
    add_provenance(freeze['graph_sources'])
    add(Path(__file__),'assembly_protocol');add(Path(__file__).with_name('prepare_hard.py'),'preparation_protocol')
    for driver in ['hardtrain_DRIVER.json','audit_DRIVER.json']:
        dp=directory/driver;d=read(dp)
        require(type(d.get('pid')) is int and isinstance(d.get('created'),(int,float)) and isinstance(d.get('exe'),str) and isinstance(d.get('cmdline'),list),'Recorded worker identity schema')
        add(dp,'driver_identity')
    bridged=[];evaluations=[]
    # Verify every original saved artifact even when a logical alias uses <=2000.
    for point in points:
        saved=audited[point['name']]
        require(saved['step']==point['step'] and saved['checkpoint_sha256']==point['checkpoint']['sha256'],'Original audit row checkpoint binding')
        require(all(saved.get(k) is True for k in ['saved_decode_exact','all_model_optimizer_RNG_restore_exact','all_state_unchanged','metrics_exact']),'Passed original saved decoder/state checks')
        require(point.get('saved_prediction_state_unchanged') is True,'Original decoder purity receipt')
        converted={k:add(resolve_bound(root,point[k]),k) for k in ['checkpoint','fit_eval','query_prediction']}
        if point['step']<=logical_cap:
            evaluations.append({'name':point['name'],'step':point['step'],**converted})
            bridged.append({'name':point['name'],'step':point['step'],
                'checkpoint_sha256':point['checkpoint']['sha256'],
                'fit_eval_sha256':point['fit_eval']['sha256'],
                'query_prediction_sha256':point['query_prediction']['sha256'],
                'saved_decode_exact':True,'all_state_unchanged':True,
                'all_model_optimizer_RNG_restore_exact':True,'metrics_exact':True,
                'source_completed_report_sha256':sha(cp),
                'hash_origin':'Exact point refs in original COMPLETED whose whole byte hash is bound by original independent audit; individually byte-verified again by bridge.'})
    require([r['step'] for r in evaluations]==expected_points,'All requested logical checkpoints exist')
    bridge={'schema':'root_audit_protocol_bridge_v1','pass':True,'freeze_sha256':fhash,
            'logical_arm':logical_arm,'canonical_run_id':canonical,'logical_completed_step':logical_cap,
            'original_saved_decoder_audit':original_audit_ref,'original_completed_report':completed_ref,
            'original_worker_source_sha256':freeze['source_sha256']['nas_worker.py'],
            'rows':bridged,'query_truth_present':False,'query_truth_read_by_bridge':False,
            'additional_decoder_runs':0,'scientific_retraining_updates':0,
            'protocol':'Original nas_worker.audit_point verified checkpoint, both saved decoder file hashes, exact saved decoding, all model/optimizer/RNG restoration and immutable state. Its compact audit rows omit prediction hashes. This bridge maps those hashes only from the exact COMPLETED report already bound by completed_report_sha256, after checking original audit rows, all relevant file bytes and frozen source identity.',
            'claim_boundary':'Protocol/schema mapping of an existing saved-decoder audit, not a new independent decoder audit or full-trajectory reconstruction.',
            'assembly_source_sha256':sha(__file__)}
    bp=root/f'ROOT_AUDIT_PROTOCOL_BRIDGE_hard_{logical_arm}.json';write_new(bp,bridge);bridge_ref=add(bp,'audit_protocol_bridge')
    complete={'schema':'raw_model_complete_v1','status':'COMPLETED','scope':'repeat_f0_inner',
              'logical_arm':logical_arm,'canonical_run_id':canonical,'deduplicated':logical_arm!=canonical,
              'logical_step_cap':logical_cap,'canonical_actual_step_cap':report['science_updates'],
              'freeze':freeze_ref,'saved_decoder_audit':bridge_ref,'evaluations':evaluations,
              'artifacts':list(artifacts.values()),'new_decoder_or_training_runs_by_assembly':0,
              'query_truth_read_by_assembly':False,'local_score_not_yet_computed':True,
              'scope_note':'Logical aliases share the exact hard topology, common slot initialization and frozen recipe; each uses only its predeclared saved endpoint subset. Original source audit remains preserved in artifacts.'}
    output=root/f'COMPLETE_hard_{logical_arm}.json';write_new(output,complete)
    return {'complete':ref(output),'bridge':ref(bp),'logical_arm':logical_arm,'canonical':canonical,'points':len(evaluations),'artifacts':len(artifacts)}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=ROOT)
    ap.add_argument('--arm',required=True,choices=['L_PT','U_PT','STATIC','RANDOM'])
    ap.add_argument('--plan',type=Path)
    a=ap.parse_args();print(json.dumps(assemble(a.root,a.arm,a.plan),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
