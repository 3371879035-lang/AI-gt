"""Freeze five recipes, then prepare actual full FIT / row-excluding teachers."""
import argparse,shutil
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from evidence import ROOT,read,write,sha
PROJECT=ROOT.parent.parent
RAW=PROJECT/'repro_repo/work/v20y_final_20260926/data'
HANDOFF=PROJECT/'research/TOP5_RESEARCH_HANDOFF_20261001'
CANONICAL=PROJECT/'research/overnight_20260930'
FEATURES=['air_volume','cold_air_press','hot_air_press','oxygen','hot_air_temp','coal_rate','humidity','gas_rate','furnace_top_press','upper_press_diff','lower_press_diff','total_press_diff','air_press_ratio','furnace_top_temp_avg','air_speed','furnace_throat_temp','pig','all_quality','consumption','fuel_rate','coke_rate','spout_no']
NAMES=['01_PairedMean_Product_PC','02_V18_RowContext_Product','03_V13_FeatureTask_Product','04_V14_Jacobian_Product','05_V12_LocalContext_Product']
def copy_source():
    dst=ROOT/'source/adapters';dst.mkdir(parents=True,exist_ok=True)
    origin=HANDOFF/NAMES[1]/'frozen_code'
    required=['adapter.py','common.py','expert_model.py','factor_model.py','local_context_model.py','pair_model.py','paired_model.py','residual.py','joint_row_model.py','sensitivity_context_model.py','sensitivity_net.py']
    provenance={}
    for n in required:
        p=origin/n;shutil.copy2(p,dst/n);provenance[n]={'origin':str(p),'sha256':sha(p)}
        for candidate in NAMES:
            prior=HANDOFF/candidate/'frozen_code'/n
            if prior.exists() and sha(prior)!=sha(p):raise ValueError('Model dependency changed across handoff: '+n)
    p=HANDOFF/NAMES[2]/'frozen_code/task_context_model.py';shutil.copy2(p,dst/p.name);provenance[p.name]={'origin':str(p),'sha256':sha(p)}
    t2=ROOT/'source/t2';t2.mkdir(parents=True,exist_ok=True)
    for n in ['canonical_parent.py','legacy_parent_protocol.py']:shutil.copy2(CANONICAL/n,t2/n)
    shutil.copytree(CANONICAL/'canonical_source',t2/'canonical_source',ignore=shutil.ignore_patterns('__pycache__','*.pyc'),dirs_exist_ok=True)
    # The canonical source bundle contains only training/inference code + recipes.
    for p in (t2/'canonical_source').rglob('*'):
        if p.is_file() and p.suffix not in ('.py','.json'):raise ValueError('Unexpected canonical source asset: '+str(p))
    write(ROOT/'SOURCE_PROVENANCE.json',provenance)
def frame(kind,raw=RAW):
    a=pd.read_csv(raw/(kind+'_samples.csv'));b=pd.read_csv(raw/(kind+'_features.csv'))
    if not a.sample_id.is_unique or not b.sample_id.is_unique or set(a.sample_id)!=set(b.sample_id):raise ValueError('Official IDs mismatch')
    if kind=='test' and set(a.columns)|set(b.columns)!=set(['sample_id']+FEATURES):raise ValueError('Unexpected test fields / labels')
    d=a.merge(b,on='sample_id',sort=False,validate='one_to_one')
    if d.sample_id.tolist()!=a.sample_id.tolist() or not np.isfinite(d[FEATURES].to_numpy(float)).all():raise ValueError('Official order/feature violation')
    return d
def prepare(raw=RAW,recipe_template=None,portable=False):
    if (ROOT/'SESSION.json').exists():raise FileExistsError('Full export already prepared; do not reinitialize')
    choices=[]
    if recipe_template:
        template=read(recipe_template);choices=template['candidates']
        if [c['id'] for c in choices]!=NAMES or template['head_weights']!=[1/3]*3:raise ValueError('Frozen recipe template schema')
        if not (ROOT/'source/t2/canonical_parent.py').exists():raise ValueError('Missing portable scratch-training source')
        write(ROOT/'SOURCE_PROVENANCE.json',dict(portable_source_template=True,source_files={p.relative_to(ROOT).as_posix():sha(p) for p in (ROOT/'source').rglob('*') if p.is_file()},frozen_template_sha256=sha(recipe_template)))
    else:
        copy_source()
        for i,n in enumerate(NAMES):
            m=read(HANDOFF/n/'MANIFEST.json')
            choices.append(dict(id=n,display_name=m['name'],heads=[dict(origin_fold=f['fold'],graph=f['graph'],steps=f['steps'],mix=f['mix'],seed=20261001) for f in m['folds']],origin_manifest_sha256=sha(HANDOFF/n/'MANIFEST.json')))
    # Persist before reading any test features or predictions. No outer/official
    # number is used to select graph, step count, mixture, or ensemble weight.
    recipe=dict(schema='full_refit_equal_weight_frozen_fold_recipes_v1',frozen_at=datetime.now().astimezone().isoformat(),candidates=choices,head_weights=[1/3]*3,
        official_score_used=False,test_labels_used=False,new_search=False,train_scope='All 2754 official training rows after recipe freeze',
        deployment_extension_not_existing_fold_ensemble=True,independent_validation_claim=False,
        old_confirmation_rows_enter_final_refit_not_policy_reward=True,iron='Actual full-data canonical T2 inference, shared across candidates',
        experimental_exports_not_proven_improvements=True)
    write(ROOT/'FROZEN_RECIPES.json',recipe)
    raw=Path(raw);a=frame('train',raw);b=frame('test',raw);x=a[FEATURES].to_numpy(float);y=a[['tap_iron','tap_time_len']].to_numpy(float);ids=a.sample_id.to_numpy(str)
    q=b[FEATURES].to_numpy(float);qids=b.sample_id.to_numpy(str);names=np.array(FEATURES)
    if len(x)!=2754 or len(q)!=322 or set(ids)&set(qids) or not np.isfinite(y).all() or (y<=0).any():raise ValueError('Official round2 schema')
    bank=PROJECT/'research/context_dream_20261001/data/dataset.npz'
    if not portable:
        with np.load(bank,allow_pickle=False) as z:
            if any(not np.array_equal(v,z[k]) for k,v in [('X',x),('y',y),('ids',ids),('names',names)]):raise ValueError('Official full training differs from audited historical bank')
    source_hashes={n:sha(raw/n) for n in ('train_samples.csv','train_features.csv','test_samples.csv','test_features.csv')}
    if source_hashes['train_samples.csv']!='1af35e31acb9aa6069903925f7d5e5f472668e080da962e5608f3f9a69f1f9ba' or source_hashes['train_features.csv']!='9d8e243379b2be13da9884750d26c0825da9bb57df4aa1e57f3537d0ec9284c6':raise ValueError('Official source changed')
    data=ROOT/'data';data.mkdir(exist_ok=True)
    np.savez_compressed(data/'official_train.npz',X=x,y=y,ids=ids,names=names)
    np.savez_compressed(data/'official_test_features.npz',X=q,ids=qids,names=names)
    jobs=[]
    def job(jid,tr,va,kind,episode=None,is_test=False):
        tx,tids=(q,qids) if is_test else (x[va],ids[va])
        if set(ids[tr])&set(tids):raise ValueError('Teacher FIT/query overlap')
        inp=data/(jid+'.npz');np.savez_compressed(inp,fit_x=x[tr],fit_y=y[tr],fit_ids=ids[tr],query_x=tx,query_ids=tids,names=names)
        j=dict(id=jid,kind=kind,episode=episode,script='teacher_worker.py',data=str(inp),data_sha256=sha(inp),out=str(ROOT/'teachers'/jid),
            canonical_parent=str(ROOT/'source/t2/canonical_parent.py'),official_source_hashes=source_hashes,fit_indices=tr.tolist(),query_indices=[] if is_test else va.tolist(),is_test=is_test)
        jobs.append(j);return jid
    job('full_test',np.arange(len(x)),None,'full',is_test=True)
    episodes=[]
    for e,(support,query) in enumerate(KFold(3,shuffle=True,random_state=13001).split(x)):
        parent=job(f'fit_oof{e}',support,query,'fit_oof',episode=e);memory=[]
        for k,(tr,va) in enumerate(KFold(3,shuffle=True,random_state=22001+e).split(support)):
            tr=support[tr];va=support[va]
            if set(ids[tr])&set(ids[query]) or set(ids[va])&set(ids[query]):raise ValueError('Episode query leaked into memory teacher')
            memory.append(job(f'episode{e}_memory_oof{k}',tr,va,'memory',episode=e))
        episodes.append(dict(episode=e,support_indices=support.tolist(),query_indices=query.tolist(),query_teacher=parent,memory_teachers=memory))
    for count in (2,5):
        for k,(tr,va) in enumerate(KFold(count,shuffle=True,random_state=21001+count).split(x)):job(f'size{count}_{k}',tr,va,'size'+str(count))
    worker_sources={n:sha(ROOT/n) for n in ('evidence.py','teacher_worker.py','sensitivity.py')}
    contract={str(p):sha(p) for p in (ROOT/'source/t2').rglob('*') if p.is_file()}
    for j in jobs:j.update(sources=worker_sources,source_contract=contract)
    write(ROOT/'SESSION.json',dict(schema='actual_full_2754_training_export_v1',teacher_jobs=jobs,episodes=episodes,official_source_hashes=source_hashes,
        train_sha256=sha(data/'official_train.npz'),test_feature_sha256=sha(data/'official_test_features.npz'),frozen_recipes_sha256=sha(ROOT/'FROZEN_RECIPES.json'),
        full_train_rows=len(x),test_rows=len(q),teacher_count=len(jobs),row_exclusion_checked=True,test_targets_absent=True,source_provenance_sha256=sha(ROOT/'SOURCE_PROVENANCE.json')))
    print('Frozen 5 candidates / 15 full-refit heads; prepared '+str(len(jobs))+' legal cold T2 teacher jobs',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--official-data',type=Path,default=RAW);p.add_argument('--recipe-template',type=Path);p.add_argument('--portable',action='store_true');a=p.parse_args();prepare(a.official_data,a.recipe_template,a.portable)
