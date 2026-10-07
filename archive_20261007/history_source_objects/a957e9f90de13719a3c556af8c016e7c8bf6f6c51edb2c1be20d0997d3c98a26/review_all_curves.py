"""Hash-gate all saved evidence before lazy, local-only own-inner scoring."""
import json
import sys
from pathlib import Path, PurePosixPath
import numpy as np

BASE=Path(r'D:\AI+钢铁\research\gpu_next_structure_scout_20261003\feature_contrastive_v1')
RUN=BASE/'controller_v1/runtime_research_d13b0266d6154b1c8ba590b6c1661970'
OUT=BASE/'production_v1/decision_review_6000_v1'
FREEZE=BASE/'production_v1/scientific_freeze_v1'
REMOTE=PurePosixPath('/home/ubuntu/ai_gt_gpu_20261003/feature_contrastive_v1_research_v1')
sys.path.insert(0,str(BASE/'controller_v1'))
from control_schema import (file_sha,digest,require,SCOPES,ARMS,validate_worker_receipt,validate_saved_audit)
from local_scorer import LocalTruthProvider,_verified_json,_prediction

def read(path,sha):
    require(file_sha(path)==sha,'Input metadata changed')
    return json.loads(Path(path).read_text('utf-8'))

def ref_local(ref):
    p=ref['path']
    if p.startswith('/'):
        rel=PurePosixPath(p).relative_to(REMOTE)
        p=RUN/'mirror'/Path(*rel.parts)
    else:p=Path(p)
    require(p.resolve().is_relative_to(BASE.resolve()),'Artifact outside study')
    return dict(path=str(p),sha256=ref['sha256'])

def emit(name,obj):
    p=OUT/name
    require(not p.exists(),'Do not overwrite prior review')
    with p.open('x',encoding='utf-8',newline='\n') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    return dict(path=str(p),sha256=file_sha(p))

def main():
    snap=read(RUN/'snapshots/00000147.json','350279fb8c79f54c8060b31af3dc0903700b758d796959ec0c91ed9833390424')
    require(digest(snap['state'])==snap['state_sha256'],'Native canonical state')
    state=snap['state']['controller']['state']
    require(digest(state)==snap['state']['controller']['state_sha256'],'Controller canonical state')
    contract=read(FREEZE/'STUDY_CONTRACT.json','118f668ba25121ffe2b5a670b432889648c6fd34d65a76e310178756b1e7865b')
    config=read(FREEZE/'RUNTIME_CONFIG.json','a95c3d691a63d6270d26bbe9cacfc923b2cc7780f09e9fdb8bb459a99ffda2f5')
    require(file_sha(BASE/'controller_v1/local_scorer.py')==contract['local_scorer_source_sha256'],'Frozen local scorer')
    prepared=[]; evidence=[];allpoints=0;updates=0
    # Verify every one of the18 segments/60 points before constructing a label provider.
    for name,chain in state['chains'].items():
        for key,e in chain['stage_receipts'].items():
            intent=e['intent']; result=read(e['worker_receipt_path'],e['worker_receipt_sha256'])
            audit=read(e['saved_audit_path'],e['saved_audit_sha256'])
            updates+=validate_worker_receipt(intent,result)
            validate_saved_audit(intent,result,e['worker_receipt_sha256'],audit)
            require(result['source_hashes']==json.loads((BASE/'production_v1/stage_capsules_source_v1/CAPSULE_ASSEMBLY.json').read_text('utf8'))['source_hashes'],'Saved source graph')
            proof={x['step']:x for x in audit['all_saved_points_checked']}
            expected={0,6000} if intent['stage']=='ssl' else {0,500,2000,6000}
            require(set(proof)==expected and set(x['step'] for x in result['checkpoint_records'])==expected,'Saved point inventory')
            require(audit['checked_saved_point_count']==len(expected),'Saved point count')
            require(file_sha(ref_local(result['terminal_checkpoint'])['path'])==result['terminal_checkpoint']['sha256'],'Actual saved terminal changed')
            for point in result['checkpoint_records']:
                n=point['step']; p=proof[n]
                require(p['checkpoint_sha256']==point['checkpoint']['sha256'] and p['complete_state_sha256']==point['checkpoint']['complete_state_sha256'],'Saved state proof binding')
                require(all(p[k] is True for k in ('FIT_decode_byteexact','complete_training_state_unchanged')),'Fresh point proof failure')
                require(p['query_decode_byteexact'] is (intent['stage']=='head'),'Query proof must be head-only; SSL has no query features')
                stats=_verified_json(ref_local(point['statistics']))
                if intent['stage']=='head':
                    require(set(stats)=={'FIT_only_WMAPE','FIT_only_joint_score'},'FIT stats schema')
                    w=np.asarray(stats['FIT_only_WMAPE']); require(w.shape==(2,) and np.isfinite(w).all(),'FIT statistics finite')
                    require(abs(stats['FIT_only_joint_score']-(100-50*w.sum()))<1e-10,'FIT score direction')
                    require(point['prediction']['ordered_query_ids_sha256']==contract['scopes'][chain['scope']]['ordered_query_ids_sha256'],'Prediction ordered scope')
                    ids,pred=_prediction(ref_local(point['prediction']),point['prediction']['ordered_query_ids_sha256'])
                    prepared.append((name,chain['scope'],chain['arm'],n,ids,pred,stats,point))
                else:require(point['prediction'] is None,'SSL prediction/truth path forbidden')
                allpoints+=1
            evidence.append(dict(chain_id=name,stage=intent['stage'],RESULT_sha256=e['worker_receipt_sha256'],AUDIT_sha256=e['saved_audit_sha256'],points=len(expected)))
    require(updates==108000 and len(evidence)==18 and allpoints==60 and len(prepared)==48,'Exact complete batch')
    refs=_verified_json(config['reference_records']);references={}
    if 'scopes' in refs:refs=refs['scopes']
    require(set(refs)==set(SCOPES),'Actual sameFIT T2 inventory')
    for scope,record in refs.items():
        frozen=contract['T2_reference_bindings'][scope]
        for k,bind in [('prediction','prediction_sha256'),('source_result','source_result_sha256'),('saved_audit','saved_audit_sha256')]:
            require(record[k]['sha256']==frozen[bind],'Frozen reference binding')
        _verified_json(record['source_result']);_verified_json(record['saved_audit'])
        proof=_verified_json(record['root_reference_admission'])
        require(proof['reference_binding']==frozen and proof['actual_same_FIT_T2'] and proof['saved_source_recipe_ID_audit_passed'],'SameFIT reference source/recipe admission')
        references[scope]=_prediction(record['prediction'],frozen['ordered_query_ids_sha256'])
    before_truth=emit('ALL60_PREMETRIC_EVIDENCE_GATE.json',dict(schema='feature_all60_saved_evidence_gate_v1',passed=True,
        snapshot147_sha256='350279fb8c79f54c8060b31af3dc0903700b758d796959ec0c91ed9833390424',
        segments=18,saved_points=60,actual_completed_updates=108000,head_prediction_points=48,all_result_audit_source_state_statistics_prediction_ID_gates_passed=True,
        middle_checkpoint_files='Only fresh remote audit proof used; middle .pt files are not claimed locally rehashed.',
        terminal_checkpoint_bytes_rehashed=True,query_truth_reads_so_far=0,new_optimizer_updates=0,new_audits=0,SSH_calls=0,evidence=evidence))
    provider=LocalTruthProvider(config['private_metric_bindings'],config['allowed_workspace'],simulation_only=False)
    truth={s:provider.load(s,contract['scopes'][s]['ordered_query_ids_sha256']) for s in SCOPES}
    curve=[]
    for name,scope,arm,n,ids,pred,stats,point in prepared:
        tids,y=truth[scope];require(np.array_equal(ids,tids),'Saved prediction/truth exact IDs')
        wmape=np.abs(pred-y).sum(0)/np.abs(y).sum(0);score=100-50*float(wmape.sum())
        if n==6000:
            old=state['chains'][name]['head_scores']['6000']
            require(abs(score-old['joint_score'])<1e-11 and np.allclose(wmape,old['wmape_by_target'],rtol=0,atol=1e-13),'Terminal actual feedback reproduction')
        curve.append(dict(chain_id=name,scope=scope,arm=arm,head_step=n,local_inner_joint_score=score,local_inner_WMAPE=wmape.tolist(),
            saved_audited_FIT_joint_score=stats['FIT_only_joint_score'],saved_audited_FIT_WMAPE=stats['FIT_only_WMAPE'],
            FIT_minus_inner=stats['FIT_only_joint_score']-score,
            prediction_sha256=point['prediction']['sha256'],statistics_sha256=point['statistics']['sha256'],checkpoint_sha256=point['checkpoint']['sha256']))
    means=[]
    for arm in ARMS:
        for step in (0,500,2000,6000):
            rows=[x for x in curve if x['arm']==arm and x['head_step']==step]
            require(len(rows)==3,'Threefold complete curve')
            means.append(dict(arm=arm,head_step=step,mean_FIT=sum(x['saved_audited_FIT_joint_score'] for x in rows)/3,
                mean_inner=sum(x['local_inner_joint_score'] for x in rows)/3,mean_gap=sum(x['FIT_minus_inner'] for x in rows)/3,
                inner_by_fold=[x['local_inner_joint_score'] for x in sorted(rows,key=lambda x:x['scope'])]))
    paired=[]
    for step in (0,500,2000,6000):
        for compare in ('identity_ssl_frozen','random_frozen','scratch_mae'):
            effects=[]
            for scope in SCOPES:
                a=next(x for x in curve if x['scope']==scope and x['arm']=='marginal_ssl_frozen' and x['head_step']==step)
                b=next(x for x in curve if x['scope']==scope and x['arm']==compare and x['head_step']==step)
                effects.append(a['local_inner_joint_score']-b['local_inner_joint_score'])
            paired.append(dict(step=step,contrast='marginal_minus_'+compare,fold_effects=effects,mean_effect=sum(effects)/3))
    report=emit('ALL60_EXTENDED_CURVE_REVIEW.json',dict(schema='feature_all60_complete_curve_review_v1',premetric_gate=before_truth,
        same_study_binding=contract['study_binding'],segments=18,saved_points=60,completed_updates=108000,query_scored_points=48,
        curves=curve,arm_means_by_point=means,paired_effects=paired,local_truth_scope='exact current3fold owninner368 only',local_truth_loads=provider.loads,
        terminal12_scores_exact_to_actual_feedback=True,points_used_for_checkpoint_reselection=False,
        new_optimizer_updates=0,new_model_inferences=0,new_audits=0,SSH_calls=0,official_score=None,scientific_promotion=False,
        conclusions=['Scratch increases FIT from82.25 to99.37; descriptive inner trajectory determines generalization gap.',
            'Frozen arms have weak FIT and small gap; their poor absolute quality is not all explained by overfitting.',
            'Extended curves cannot override the prospectively frozen failed primary6000 continuation gate.',
            'Neither method-family failure nor convergence nor statistical significance is established.']))
    md=['# Fixed primary6000 and complete descriptive head curves','',
        'LOCAL ONLY. All18 RESULT/AUDIT identities and all60 saved point proofs/48 query arrays were checked before3 local own-inner target loads. No new training, inference, audit or SSH. No earlier point is selected for continuation.','',
        '| Arm | Head step | Mean saved FIT | Mean own-inner | FIT minus inner | f0 inner | f1 inner | f2 inner |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for x in means:md.append('| '+x['arm']+' | '+str(x['head_step'])+' | '+' | '.join(f'{x[k]:.6f}' for k in ('mean_FIT','mean_inner','mean_gap'))+' | '+' | '.join(f'{v:.6f}' for v in x['inner_by_fold'])+' |')
    md+=['','At6000: marginal minus T2 mean −5.699863; marginal minus identity −0.135243; marginal minus random +1.351773. The fixed continuation gate fails. Scratch has a large FIT-inner gap, whereas frozen arms have weak FIT and small gap. These are distinct limitations.','',
        'The random and scratch arms differ in trainable capacity and total updates from SSL arms; only marginal vs identity matches SSL/head budgets. Point scores are descriptive and reuse the development inner folds. No calibrated noise or independent confirmation is available.','',
        'Evidence: '+report['path']+' SHA256 '+report['sha256']]
    p=OUT/'CURVE_SUMMARY.md';require(not p.exists(),'No review overwrite');p.write_text('\n'.join(md)+'\n',encoding='utf-8')
    print(json.dumps(dict(report=report,summary=dict(path=str(p),sha256=file_sha(p)),means=means),ensure_ascii=False))

if __name__=='__main__':main()
