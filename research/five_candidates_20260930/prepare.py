"""Read-only audit of the DeepSeek workspace; freeze five candidate recipes."""
from pathlib import Path
import json, hashlib, shutil, ast
import numpy as np

ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[1]
DS=Path(r'D:\AI+钢铁1')
def read(p):return json.loads(Path(p).read_text('utf-8-sig'))
def save(p,obj):Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    ROOT.mkdir(exist_ok=True);source=ROOT/'source';source.mkdir(exist_ok=True)
    src=REPO/'repro_repo/work/structural_dream_20260927_r03_confirm/distribution.py'
    ext=DS/'research/dist_ext/distribution_ext.py'
    origins={}
    for name,p in [('distribution.py',src),('distribution_ext.py',ext)]:
        text=p.read_text('utf-8');assert text.count('    return infer, meta')==1
        # Export the final refit's parameters, without changing fitting or prediction.
        hook="    global EXPORTED_CHECKPOINT\n    EXPORTED_CHECKPOINT = {'recipe': dict(p), 'seed': int(seed), 'cols': list(cols), 'center': center.tolist(), 'scale': scale.tolist(), 'state_dict': {k: v.detach().cpu().clone() for k,v in model.state_dict().items()}}\n"
        target=source/name;target.write_text(text.replace('    return infer, meta',hook+'    return infer, meta'),encoding='utf-8')
        ast.parse(target.read_text('utf-8'));origins[name]={'origin':str(p),'origin_sha256':sha(p),'export_source_sha256':sha(target)}
    save(ROOT/'SOURCE_ORIGINS.json',origins)
    base=read(REPO/'repro_repo/work/structural_dream_20260927_r03_submission/CANDIDATES.json')[0]['recipe']
    proto=read(REPO/'research/overnight_20260930/data/protocol.json')
    with np.load(REPO/'research/overnight_20260930/data/dataset.npz') as z:y=z['y']
    parents={}
    for fold in ('dev0','dev1','dev2'):
        pp=list((REPO/'research/overnight_20260930/data/parents/canonical_fixed_T2_seven_network_v1'/fold).glob('*/predictions.npz'))
        assert len(pp)==1
        with np.load(pp[0]) as z:parents[fold]=(z['valid_idx'].copy(),z['valid_pred'].copy())
        assert parents[fold][0].tolist()==proto['splits'][fold]['valid']
    trace=REPO/'research/dream-rsi-20260930'
    ledger=[json.loads(t) for t in (trace/'ledgers/worlds.jsonl').read_text('utf-8').splitlines() if t.strip()]
    latest={v['world']:v for v in ledger}
    ranking=[]
    for p in (trace/'worlds').glob('*.npz'):
        gains=[];mae=[];shift=[]
        with np.load(p) as z:
            for f in ('dev0','dev1','dev2'):
                ix,par=parents[f];child=z[f];assert child.shape==(len(ix),)
                wp=abs(y[ix,1]-par[:,1]).sum()/y[ix,1].sum();wc=abs(y[ix,1]-child).sum()/y[ix,1].sum()
                gains.append(float(50*(wp-wc)));mae.append(float(np.mean(abs(y[ix,1]-child)-abs(y[ix,1]-par[:,1]))));shift.append(float(np.mean(child-par[:,1])))
        ranking.append({'world':p.stem,'axis':latest[p.stem]['axis'],'mean_local_score_gain_vs_actual_T2':float(np.mean(gains)),'fold_score_gains':gains,'mae_change_minutes':mae,'level_change_minutes':shift,'validation_prediction_sha256':sha(p)})
    ranking.sort(key=lambda v:v['mean_local_score_gain_vs_actual_T2'],reverse=True)
    audit={'ledger_lines':len(ledger),'unique_world_names':len(latest),'promoted_prediction_files':len(ranking),
        'official_receipts_verified_from_local_record_only':read(REPO/'research/overnight_20260930/compliance/COMPLIANCE_GATES.json')['reproduction_target'],
        'findings':[
            '443 ledger rows contain367 unique world names; repeated names are not independent research worlds.',
            'Engine selection compared worlds with mean(six base experts), not the submitted full T2.',
            'gate_promoted uses seeds1..6 on the already selected2065 rows; final_confirm reuses seed6 and these predictions. It is not untouched model validation.',
            'Published s units are incorrect: labels and CSV output use minutes. These MAE deltas are minutes.',
            'ThreadPool fits reset shared torch RNG. New models below train in isolated processes, so copied validation predictions are historical evidence, not exact promises for regenerated models.',
            'Original W07b kit contains test prediction arrays, not learned weights; copied arrays alone do not establish model inference reproducibility.',
            'W07b base6 actually has7 members, including260975. Regeneration preserves explicit archived role indices rather than the misleading name.',
            'The empirical V-law is not used to predict official scores or to calibrate the new models. No test labels or official scores train these candidates.',
            'Zero strict-gate passes does not prove that all architectures or all363+recipes are exhausted.'
        ],'matched_local_ranking':ranking,'full_origin_time_snapshot_verification_pending':True}
    save(ROOT/'AUDIT.json',audit)
    # Freeze before any new fitting. Four architectural alternatives plus archived W07b.
    chosen=['deep_c238','narrow_c41','huber_c16','wf10_c66']
    candidates=[{'id':'01_T2W07b_TrainCal_Rebuilt','kind':'w07b','original_recipe_rebuilt':True,'test_batch_mean_neutralisation_removed':True}]
    jobs=[]
    mutations={'deep':{'depth':4},'narrow':{'width':10,'depth':3},'huber':{'mode':'huber'},'wf10':{'inner_fraction':.3}}
    for n,name in enumerate(chosen,2):
        entry=latest[name];axis=entry['axis'];cfg={**base,**mutations[axis]}
        # Historical engine intensified an axis after a previously promising run.
        promising=False
        for h in ledger:
            if h['world']==name:break
            if h.get('axis')==axis and h.get('helps',0)>=2 and h.get('pooled',1)<0:promising=True
        offsets=[0,137,274,411] if promising else [0,137]
        cid=f'{n:02d}_{name}_Rebuilt';jids=[]
        for off in offsets:
            jid=f'{name}_{entry["seed"]+off}';jids.append(jid)
            jobs.append({'id':jid,'recipe':cfg,'seed':entry['seed']+off,'module':'distribution_ext.py' if axis=='huber' else 'distribution.py'})
        candidates.append({'id':cid,'kind':'world','historical_world':name,'axis':axis,'jobs':jids,'deploy':'raw architecture Time prediction; T2 Iron parameters retained','historical_scope':'Cached validation is versus actual T2 in AUDIT, but isolated-process full refits are new models, not byte-identical copies of historical threaded fitting.'})
    members=read(DS/'research/t2_w07b/T2_W07b_kit/model/members.json')
    roles=read(DS/'research/t2_w07b/T2_W07b_kit/model/roles.json')
    candidates[0].update(members=members,roles=roles,deploy='Same explicit19-member/7-base-member archived weight formula; calibration shift frozen from training-only OOF predictions. No test-batch statistics or cached reference CSV used for deployment.')
    p0=base['pair_names']
    for m in members:
        if m['tag']=='base' and m['seed'] in (260927,260928,260931,260932,260933,260934):continue
        cfg=json.loads(json.dumps(base));tag=m['tag']
        if tag.startswith('d'):cfg['depth']=int(tag[1:])
        elif tag=='w32':cfg['width']=32
        elif tag=='lr2':cfg['learning_rate']=.002
        elif tag=='p1':cfg['pair_names']=p0[:1]
        elif tag=='p3':cfg['pair_names']=p0[:2]+[['hot_air_temp','coke_rate']]
        elif tag=='p4':cfg['pair_names']=p0+[['hot_air_temp','coke_rate']]
        elif tag=='p6':cfg['pair_names']=p0+[['hot_air_temp','coke_rate'],['furnace_throat_temp','all_quality'],['air_press_ratio','spout_no']]
        elif tag=='quant':cfg.update(mode='auxiliary_quantiles',aux_weight=.2)
        elif tag!='base':raise ValueError(tag)
        jid=f'pool_{tag}_{m["seed"]}';m['rebuilt_job']=jid;jobs.append({'id':jid,'recipe':cfg,'seed':m['seed'],'module':'distribution.py'})
    pools=[DS/'research/overnight_20260929_new/pool',REPO/'research/overnight_20260929/pool',DS/'research/a4/pool',DS/'research/a3/pool']
    six=[260927,260928,260931,260932,260933,260934];paired=[];differences=[];calibration_hashes={}
    for fold in ('dev0','dev1','dev2'):
        ix,par=parents[fold]
        bspec=read(REPO/'research/overnight_20260930/BANK_FOLDS_B017.json')
        spec=next(v for v in bspec if v['id']==fold) if isinstance(bspec,list) else bspec[fold]
        assert sha(spec['bank_path'])==spec['bank_hash']
        with np.load(spec['bank_path']) as z:bank=z['valid_bank']
        component=[]
        for m in members:
            if m['tag']=='base' and m['seed'] in six:a=bank[:,2+six.index(m['seed'])]
            else:
                path=next((p/f'{m["tag"]}__{m["seed"]}__{fold}.npz' for p in pools if (p/f'{m["tag"]}__{m["seed"]}__{fold}.npz').exists()),None)
                if path is None:raise FileNotFoundError(f'{m["tag"]}/{m["seed"]}/{fold}')
                with np.load(path) as z:a=z['time']
                calibration_hashes[str(path)]=sha(path)
            assert a.shape==(len(ix),);component.append(a)
        component=np.array(component);actual_baseline=2*par[:,1]-bank[:,2:8].mean(1)
        raw=.5*(.7*actual_baseline+.3*component[roles['base6']].mean(0))+.5*component[roles['top16']].mean(0)
        differences.extend((raw-par[:,1]).tolist());paired.append((fold,ix,par,raw))
    shift=float(np.mean(differences));paired_summary=[]
    for fold,ix,par,raw in paired:
        time=raw-shift;w=abs(y[ix,1]-time).sum()/y[ix,1].sum();wp=abs(y[ix,1]-par[:,1]).sum()/y[ix,1].sum()
        paired_summary.append({'fold':fold,'score_gain':float(50*(wp-w)),'calibration_fit_reuses_historical_OOF':True})
    candidates[0]['training_only_calibration_minutes']=shift
    candidates[0]['calibration_source_sha256']=calibration_hashes
    candidates[0]['historical_calibrated_local_evidence']=paired_summary
    save(ROOT/'FROZEN_SELECTION.json',{'criterion':'Matched local evidence plus distinct architecture and unsubmitted status; no requirement that every candidate beats local T2; no official-score surrogate, no cherry-picked checkpoint or seed after fitting.','candidates':candidates,'jobs':jobs})
    for j in jobs:save(ROOT/'jobs'/f'{j["id"]}.json',j)
    print(json.dumps({'candidates':[v['id'] for v in candidates],'full_refit_jobs':len(jobs),'top_matched_local':ranking[:8]},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
