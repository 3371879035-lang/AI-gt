"""LOCAL ONLY. Gate all6 frozen saved-function projections before query truth.

This scorer is never uploaded. No training, projection fitting, mixing, model
selection, test decoding or candidate promotion is performed here.
"""
from pathlib import Path
import os,json,hashlib,datetime
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='2'
import numpy as np,pandas as pd,torch
torch.set_num_threads(2)
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PROBE=ROOT/'gpu_concept_probe'
OUT=HERE/'projection'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def require(condition,message):
    if not condition:raise ValueError(message)
def array(x):return x.detach().cpu().numpy() if isinstance(x,torch.Tensor) else np.asarray(x)
def metric(y,p):
    p=array(p);y=array(y)
    require(p.shape==y.shape and np.isfinite(p).all() and (p>0).all(),'Finite positive physicalprediction shape')
    w=abs(y-p).sum(0)/abs(y).sum(0)
    return {'wmape_iron':float(w[0]),'wmape_time':float(w[1]),'mae_iron':float(abs(y[:,0]-p[:,0]).mean()),'mae_time':float(abs(y[:,1]-p[:,1]).mean()),'local_score':float(100-50*w.sum())}
def diff(a,b):return {k:float(a[k]-b[k]) for k in ['wmape_iron','wmape_time','local_score']}

def source_binding(binding):
    if isinstance(binding,str):
        found=[p for folder in [HERE,OUT] for p in folder.glob('*.py') if sha(p)==binding]
        require(bool(found),'Projection worker source hash has no local exact match')
        return [{'path':str(p),'sha256':binding} for p in found]
    require(isinstance(binding,dict) and bool(binding),'Nonempty projection source binding')
    rows=[]
    for name,h in binding.items():
        require(isinstance(name,str) and Path(name).name==name,'Source binding basename only')
        matches=[p for p in [HERE/name,OUT/name] if p.is_file() and sha(p)==h]
        require(bool(matches),'Projection source mismatch '+name)
        rows.append({'path':str(matches[0]),'sha256':h})
    return rows

def gate_all():
    require((OUT/'COMPLETED.json').is_file() and (OUT/'FREEZE.json').is_file(),'Entire6projection batch not complete')
    done=read(OUT/'COMPLETED.json');freeze=read(OUT/'FREEZE.json')
    require(done.get('pass') is True,'Projection runtime completion gate')
    require(done['freeze_sha256']==sha(OUT/'FREEZE.json'),'Freeze identity')
    require(freeze['schema']=='saved_projection_diagnosis_v1','Projection freeze schema')
    require(freeze['source_file']=='projection_worker.py' and freeze['source_sha256']==done['source_sha256']==sha(HERE/'projection_worker.py'),'Projection frozen source')
    require(freeze['arms']==list('PCJ') and freeze['kinds']==['global','spout'] and freeze['source_step']==500,'Fixed projection origins')
    require(freeze['optimizer_updates']==0 and freeze['projection_count']==done['projection_count']==6 and freeze['query_truth_uploaded'] is False,'Freeze finite labels and clock')
    require(done['query_targets_present'] is False and done['seconds']<freeze['wall_time_cap_seconds'],'Remote budget/label boundary')
    require(freeze['initial_projection_abs_tolerance']==1e-10,'Fixed initial tolerance')
    require(sha(OUT/'COEFFICIENTS.pt')==done['coefficient_sha256'],'All fixed FIT coefficient hash')
    coefficients=torch.load(OUT/'COEFFICIENTS.pt',map_location='cpu',weights_only=False)
    require(set(coefficients)=={a+'_'+k for a in 'PCJ' for k in ['global','spout']},'Six frozen coefficient arrays')
    for name,value in coefficients.items():
        shape=(2,27) if name.endswith('_global') else (2,2,27)
        require(tuple(value.shape)==shape and bool(torch.isfinite(value).all()),'Finite fixed coefficient shape')
    sources=source_binding(done['source_sha256'])
    if 'optimizer_updates' in done:require(done['optimizer_updates']==0,'Zero updates')
    if 'query_labels_read' in done:require(done['query_labels_read'] is False,'No remotequery truth')
    actor=read(ROOT/'diagnosis_actor_v1/DECISION.json')
    require(actor['action']=='ADMIT_BOUNDED_SAVED_PROJECTION_DIAGNOSTIC' and actor['next_training_updates']==0 and actor['admitted_projection_count']==6,'Finite actor authorization')
    require(freeze['actor_decision_sha256']==sha(ROOT/'diagnosis_actor_v1/DECISION.json'),'Frozen actor decision')
    require(freeze['actor_dispatch_sha256']==sha(ROOT/'diagnosis_actor_v1/dispatch.json'),'Frozen actor dispatch')
    contract=read(PROBE/'CONTRACT.json');ch=sha(PROBE/'CONTRACT.json')
    require(freeze['original_source_contract_sha256']==ch,'Freeze original contract')
    for name,h in contract['source_sha256'].items():require(sha(PROBE/'source'/name)==h,'Frozen originalsource '+name)
    for name,h in contract['packet_sha256'].items():require(sha(PROBE/'private_packets'/name)==h,'Originalpacket '+name)
    f=torch.load(PROBE/'private_packets/FIT.pt',map_location='cpu',weights_only=False)
    q=torch.load(PROBE/'private_packets/QUERY_FEATURES.pt',map_location='cpu',weights_only=False)
    require(set(f)=={'schema','scope','ids','concepts','category','targets','statistics'},'ExactFIT schema')
    require(set(q)=={'schema','scope','ids','concepts','category'},'Queryfeatures-only schema')
    require(len(f['ids'])==1468 and len(q['ids'])==368 and not set(f['ids'])&set(q['ids']),'FITquery scope')
    histories={};oldpreds={};allsequence=[]
    for arm in 'PCJ':
        folder=PROBE/'remote_results/runs'/arm
        audit=read(folder/'AUDIT_COMPLETED.json');require(audit['pass'] is True,'Originalaudit '+arm)
        report=read(folder/'COMPLETED.json')
        require(report['source_contract_sha256']==ch and report['science_updates']==500,'Originalcontract/clock '+arm)
        require(sha(folder/'EVENTS.jsonl')==report['events_sha256'],'Oldevent hash')
        events=[json.loads(s) for s in (folder/'EVENTS.jsonl').read_text().splitlines()]
        require(len(events)==500,'Old500events')
        allsequence.append([e['batch_indices_sha256'] for e in events])
        require({r['step'] for r in report['points']}=={0,500},'Oldpointset')
        for point in report['points']:
            step=point['step'];sp=folder/f'step{step:05d}.pt';pp=folder/f'pred{step:05d}.pt'
            require(sha(sp)==point['state_sha256'] and sha(pp)==point['prediction_sha256'],'Oldstate andpred hash')
            p=torch.load(pp,map_location='cpu',weights_only=False)
            require(p['query_ids']==q['ids'],'Originalordered query')
            oldpreds[arm,step]=p;histories[arm,step]=point
    require(allsequence[0]==allsequence[1]==allsequence[2],'Originalsame rowsequence')
    for arm in 'CJ':
        for key in ['FIT_prediction','query_prediction']:
            require(torch.equal(oldpreds['P',0][key],oldpreds[arm,0][key]),'Originalsame init')
    records=done['rows'];require(len(records)==6,'Exactly6projection records')
    keys={(r['arm'],r['kind']) for r in records};require(keys=={(a,k) for a in 'PCJ' for k in ['global','spout']},'Fixed6projection set')
    predictions={};hashes=[]
    for row in records:
        arm,kind=row['arm'],row['kind'];pfile=OUT/f'pred_{arm}_{kind}.pt'
        require(row['prediction_file']==pfile.name,'Declared predictionfile')
        require(sha(pfile)==row['prediction_sha256'],'Projectionprediction hash '+arm+kind)
        require(row['original_source_contract_sha256']==ch,'Projectionoriginalcontract')
        require(row['checkpoint_sha256']==histories[arm,500]['state_sha256'],'Projectionorigin step500')
        require(row['saved_decode_exact'] is True and row['all_state_unchanged'] is True,'Originalsaveddecode/stateproof')
        parity=row['initial_projection_max_abs']
        vals=list(parity.values()) if isinstance(parity,dict) else list(parity) if isinstance(parity,list) else [parity]
        require(bool(vals) and all(np.isfinite(float(v)) and 0<=float(v)<=1e-10 for v in vals),'Initialprojection <=1e-10')
        p=torch.load(pfile,map_location='cpu',weights_only=False)
        require({'FIT_prediction','query_prediction','query_ids'}<=set(p),'Projectionartifact predictionkeys')
        require(not {'targets','query_y','query_targets','y'}&set(p),'No querylabel artifact')
        require(p['query_ids']==q['ids'],'Projectionordered query')
        if 'FIT_ids' in p:require(p['FIT_ids']==f['ids'],'Projectionordered FIT')
        for key,n in [('FIT_prediction',1468),('query_prediction',368)]:
            ar=array(p[key]);require(ar.shape==(n,2) and np.isfinite(ar).all() and (ar>0).all(),'Physicalprojection')
        predictions[arm,kind]=p;hashes.append({'arm':arm,'kind':kind,'path':str(pfile),'sha256':sha(pfile)})
    refpath=ROOT/'steel2/SAME_FIT_FULL_V16_RECEIPT.json';ref=read(refpath)
    require(ref['ordered_FIT_equal'] is True and ref['ordered_query_equal'] is True and not ref['failed'],'FULL V16 exactscope receipt')
    require(sha(ref['prediction']['path'])==ref['prediction']['sha256'],'FULL V16 prediction hash')
    scopepath=Path(ref['checkpoint_directory'])/'SCOPE.json';scope=read(scopepath)
    require(scope['fit_ids']==f['ids'],'FullV16 orderedFIT actual')
    parent=pd.read_csv(ref['prediction']['path']);require(parent.sample_id.tolist()==q['ids'],'FullV16 orderedquery actual')
    savedscore=read(PROBE/'LOCAL_SCORE.json');require(savedscore['contract_sha256']==ch,'Existingmetric contract')
    gate={'all6_projection_artifacts_complete':True,'all6_projection_hashes':hashes,'source_bindings':sources,
        'source_contract_sha256':ch,'freeze_sha256':sha(OUT/'FREEZE.json'),'completion_sha256':sha(OUT/'COMPLETED.json'),
        'all6_coefficient_arrays_sha256':done['coefficient_sha256'],
        'actor_decision_sha256':sha(ROOT/'diagnosis_actor_v1/DECISION.json'),
        'all_original_audits_and6state_prediction_hashes_match':True,'original_same_init_rows':True,
        'initialprojection_max_abs_at_most_1e_10':True,'saved_decode_exact_and_all_state_unchanged':True,
        'FULLV16_exact_orderedFITquery':True,'fullV16_receipt_sha256':sha(refpath),
        'truth_opened_before_this_gate':False,'scorer_source_sha256':sha(__file__),'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
    dump(OUT/'PRE_METRIC_GATE.json',gate)
    return f,q,parent,oldpreds,predictions,savedscore,records,gate

def main():
    require(not (OUT/'LOCAL_SCORE.json').exists(),'Projection already scored; preserve immutable prior result')
    f,q,parent,old,pred,savedscore,records,gate=gate_all()
    # Only now open local metric-only query truth. This file is never staged remotely.
    tp=ROOT.parent/'gpu_breakthrough_20261003/metric_only/repeat_f0_inner.npz'
    require(sha(tp)==savedscore['metric_truth_sha256'],'Same original metric-only truth hash')
    truth=np.load(tp,allow_pickle=False)
    require(set(truth.files)=={'query_ids','query_y'} and truth['query_ids'].tolist()==q['ids'],'Metric-only sameordered query')
    y=truth['query_y'];fit_y=array(f['targets']);full=metric(y,parent[['source_iron','source_time']].to_numpy())
    require(all(abs(full[k]-savedscore['fullV16'][k])<1e-12 for k in ['wmape_iron','wmape_time','local_score']),'FULL V16 oldscore exact')
    baselines={};rows=[]
    for a in 'PCJ':
        for s in [0,500]:
            m=metric(y,old[a,s]['query_prediction']);fm=metric(fit_y,old[a,s]['FIT_prediction'])
            past=next(r for r in savedscore['rows'] if r['arm']==a and r['step']==s)
            for k in ['wmape_iron','wmape_time','local_score']:
                require(abs(m[k]-past['inner'][k])<1e-12 and abs(fm[k]-past['FIT'][k])<1e-12,'Oldscope metric reproduction')
            baselines[a,s]={'inner':m,'FIT':fm}
        for kind in ['global','spout']:
            p=pred[a,kind];m=metric(y,p['query_prediction']);fm=metric(fit_y,p['FIT_prediction'])
            units=array(f['statistics']['units'])
            saturation={role:((array(p[key])<=units*np.exp(-6)*(1+1e-12))|(array(p[key])>=units*np.exp(6)*(1-1e-12))).sum(0).tolist()
                        for role,key in [('FIT','FIT_prediction'),('query','query_prediction')]}
            rows.append({'arm':a,'kind':kind,'origin_step':500,'inner':m,'FIT':fm,
               'physical_clamp_boundary_count_by_target':saturation,
               'inner_minus_own500':diff(m,baselines[a,500]['inner']),
               'inner_minus_shared0':diff(m,baselines[a,0]['inner']),
               'inner_minus_fullV16':diff(m,full),
               'FIT_minus_own500':diff(fm,baselines[a,500]['FIT']),
               'interpretation':'WMAPE negative=lower error; score positive=improvement. Descriptive reused-inner diagnostic, no model selection.'})
    category_contrasts=[]
    for a in 'PCJ':
        gl=next(r for r in rows if r['arm']==a and r['kind']=='global')
        sp=next(r for r in rows if r['arm']==a and r['kind']=='spout')
        category_contrasts.append({'arm':a,'spout_minus_global_inner':diff(sp['inner'],gl['inner']),'spout_minus_global_FIT':diff(sp['FIT'],gl['FIT'])})
    result={'status':'ALL6_FROZEN_PROJECTION_METRICS_COMPLETED_LOCAL_ONLY','scope':'repeat_f0_inner',
      'rows':rows,'fullV16':full,'old_baselines':[{'arm':a,'step':s,**v} for (a,s),v in baselines.items()],
      'spout_global_contrasts':category_contrasts,'runtime_rows':records,'metric_truth_sha256':sha(tp),
      'gate_sha256':sha(OUT/'PRE_METRIC_GATE.json'),'contract_sha256':gate['source_contract_sha256'],
      'freeze_sha256':gate['freeze_sha256'],'scorer_sha256':sha(__file__),
      'query_truth_kept_local':True,'all6_reported_no_selection':True,'development_inner_reused':True,
      'optimizer_updates':0,'new_model_fits':0,'candidate_promotion':False,'official_score_prediction':None,
      'interpretation_limits':['Projection removes within-input theta dependence while retaining original learnedcategory intercepts; not pure retrained capacity ablation.','FIT means use originalFIT concepts only; no query calibration, no fitting to query feedback.','Recovery of inner loss supports harmful freedom in this representation but is not a universal variance/noise decomposition.','Original STOP remains; no furthertraining/submission is authorized by a favorableprojection.']}
    dump(OUT/'LOCAL_SCORE.json',result)
    lines=['# 六个保存函数投影的本地诊断','','全部六产物及原checkpoint/数据/完整V16身份门先通过，然后才读取本地metric-only query真值。无新训练，无test推理，无候选选择。','','| arm | 投影 | FIT Iron WMAPE | FIT Time WMAPE | inner Iron WMAPE | inner Time WMAPE | inner分 | 相对自身500分 | 相对0分 | 相对完整V16分 |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append('| '+r['arm']+' | '+r['kind']+' | '+' | '.join(f'{v:.9f}' for v in [r['FIT']['wmape_iron'],r['FIT']['wmape_time'],r['inner']['wmape_iron'],r['inner']['wmape_time'],r['inner']['local_score'],r['inner_minus_own500']['local_score'],r['inner_minus_shared0']['local_score'],r['inner_minus_fullV16']['local_score']])+' |')
    lines+=['','WMAPE越低越好；分数越高越好。相对分数只比较同FIT/同query，不能推断官方分或最优结构。保留原normalization、category intercepts、目标单位及clamp；均值仅由FIT theta决定。','','投影是保存模型的反事实函数诊断，不能冒重训后的低容量模型。所有结果一起提交研究actor解释，当前停止训练决定不因个别投影好看而自动改变。']
    (OUT/'REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'status':result['status'],'rows':rows,'fullV16':full},ensure_ascii=False))

if __name__=='__main__':main()
