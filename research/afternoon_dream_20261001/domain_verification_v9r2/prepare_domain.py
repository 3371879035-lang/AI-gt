"""Freeze own-inner joint choices; add official FIT Iron to blind outer inputs."""
import shutil
from datetime import datetime
from pathlib import Path
import numpy as np
from common import ROOT,read,write,sha
from domain_model import critic as domain_critic
from drift_model import critic as drift_critic
from expert_model import critic as expert_critic
from measurement_model import critic as measurement_critic
from paired_model import critic as paired_critic
from verification_worker import load_blind,FIELDS

def prepare():
    if (ROOT/'SESSION.json').exists():raise FileExistsError('Immutable domain verification')
    (ROOT/'data').mkdir(parents=True,exist_ok=True)
    search=ROOT.parent/'domain_state_v9';drift=ROOT.parent/'teacher_drift_v6'
    expert=ROOT.parent/'expert_origin_v3';measurement=ROOT.parent/'measurement_pc_v4';paired=ROOT.parent/'paired_size_v2'
    v1=ROOT.parent/'verification_v1';v2=ROOT.parent/'paired_verification_v2';v3=ROOT.parent/'expert_verification_v3'
    v4=ROOT.parent/'measurement_verification_v4';v5=ROOT.parent/'factor_verification_v5';v6=ROOT.parent/'teacher_verification_v6'
    s=read(search/'SESSION.json');report=read(search/'REPORT.json');old=read(v1/'SESSION.json');oldjobs=read(v1/'FROZEN_JOBS.json')
    if report['status']!='DOMAIN_STATE_COMPLETED_NEEDS_SUPERVISOR':raise ValueError('Joint search not complete')
    controls=read(paired/'REPORT.json');previous={stage.name:read(stage/'REPORT.json') for stage in (drift,expert,measurement)}
    coherent=[('coherent_Product_reverse',dict(family='domain_product',adversary='reverse',head='conditioned',pc=True)),
              ('coherent_Product_detached',dict(family='domain_product',adversary='detached_control',head='conditioned',pc=True)),
              ('coherent_Attention_reverse',dict(family='domain_attention',adversary='reverse',head='conditioned',pc=True))]
    mean_graph={'family':'product','input':'teacher_level','head':'residual','supervision':'paired_mean','pc':True}
    folds=[];choices={};unvisited=[]
    for f in old['folds']:
        fold=f['fold'];tree=read(search/'controllers'/f'{fold}_TREE.json');ptree=read(paired/'controllers'/f'{fold}_TREE.json')
        cs=[('fold_winner',report['folds'][fold]['best_inner'],search)]
        for role,g in coherent:
            matches=[n for n in tree if n.get('status')=='completed' and n['graph']==g]
            if matches:cs.append((role,matches[0],search))
            else:unvisited.append({'fold':fold,'role':role,'graph':g,'reason':'not trained, no fabricated frozen epoch/mix'})
        cs += [('previous_drift_control',previous[drift.name]['folds'][fold]['best_inner'],drift),
               ('previous_expert_control',previous[expert.name]['folds'][fold]['best_inner'],expert),
               ('previous_measurement_control',previous[measurement.name]['folds'][fold]['best_inner'],measurement),
               ('multi_fit_control',controls['folds'][fold]['matched_multi_fit_control'],paired),
               ('paired_mean_control',next(n for n in ptree if n['graph']==mean_graph),paired)]
        choices[fold]=[]
        for role,n,source in cs:
            family=n['graph']['family']
            validate=domain_critic if family.startswith('domain_') else (drift_critic if family.startswith('drift_') else (expert_critic if family.startswith('expert_') else (measurement_critic if family.startswith('measurement_') else paired_critic)))
            validate(n['graph'])
            if n['selected_steps'] not in range(0,301,50) or n['mix'] not in (0.,.25,.5,1.):raise ValueError('Unproven frozen selection')
            job=n.get('source_job',n['job_id']);source=ROOT.parent if 'source_job' in n else source
            r=read(source/'results'/job/'RESULT.json')
            if r['selected_steps']!=n['selected_steps'] or r['mix']!=n['mix'] or not r['exact_model_replay']:raise ValueError('Selection provenance differs')
            choices[fold].append({'role':role,'graph':n['graph'],'steps':n['selected_steps'],'mix':n['mix'],
                'source_node':n['id'],'source_job':job,'source_result_sha256':sha(source/'results'/job/'RESULT.json')})
        datajob=next(j for j in oldjobs if j['fold']==fold and j['role']=='coherent_1');inp=Path(datajob['data'])
        if sha(inp)!=datajob['data_sha256']:raise ValueError('Cached blind outer FIT changed')
        with np.load(inp,allow_pickle=False) as z:
            expected=FIELDS
            if not expected.issubset(z.files) or set(z.files)-expected-{'episode_count'}:raise ValueError('Query target or unaudited cached input')
            d={k:z[k].copy() for k in expected}
        dest=ROOT/'data'/f'{fold}_domain_blind_refit.npz';np.savez_compressed(dest,**d);load_blind(dest)
        refs={}
        for name,stage,role in [('previous_Product_PC',v1,'previous_Product_PC'),('multi_fit_control',v1,'coherent_1'),
                              ('previous_fold_winner',v1,'fold_winner'),('Product_paired_mean',v2,'Product_paired_mean'),
                              ('paired_v2_fold_winner',v2,'fold_winner'),('previous_expert',v3,'fold_winner'),
                              ('previous_measurement',v4,'fold_winner'),('previous_factor',v5,'fold_winner'),('previous_drift',v6,'fold_winner'),('previous_joint',ROOT.parent/'joint_verification_v7','fold_winner'),('previous_pair',ROOT.parent/'pair_verification_v8','fold_winner')]:
            out=stage/'results'/f'{fold}_{role}';r=read(out/'RESULT.json')
            if not r['exact_model_replay'] or r['query_targets_present'] or sha(out/'prediction.npz')!=r['prediction_sha256']:raise ValueError('Invalid actual history')
            refs[name]={'prediction':str(out/'prediction.npz'),'sha256':r['prediction_sha256']}
        folds.append({'fold':fold,'data':str(dest),'data_sha256':sha(dest),'references':refs,
            'source_blind_FIT_sha256':datajob['data_sha256'],
            'original_final':f['original_final'],'original_final_sha256':f['original_final_sha256']})
    write(ROOT/'FROZEN_CHOICES.json',{'choices':choices,'unvisited_controls_not_fabricated':unvisited,
        'frozen_at':datetime.now().astimezone().isoformat(),'search_report_sha256':sha(search/'REPORT.json'),
        'graphs_epochs_mixes_only_inner_selected':True,'outer_truth_not_read':True,'no_cross_fold_mean_selects_graph_epoch_or_mix':True})
    sources={p.name:sha(p) for p in ROOT.glob('*.py')};snap=ROOT/'snapshots/frozen';snap.mkdir(parents=True,exist_ok=True)
    for name in sources:shutil.copy2(ROOT/name,snap/name)
    jobs=[]
    for f in folds:
        for c in choices[f['fold']]:
            jid=f"{f['fold']}_{c['role']}";jobs.append(dict(c,id=jid,fold=f['fold'],script='verification_worker.py',
                out=str(ROOT/'results'/jid),data=f['data'],data_sha256=f['data_sha256'],sources=sources,seed=s['seed']))
    write(ROOT/'FROZEN_JOBS.json',jobs)
    write(ROOT/'SESSION.json',{'sources':sources,'folds':folds,'seed':s['seed'],
        'frozen_choices_sha256':sha(ROOT/'FROZEN_CHOICES.json'),'frozen_jobs_sha256':sha(ROOT/'FROZEN_JOBS.json'),
        'source_search_manifest_sha256':sha(search/'SESSION.json'),'teacher_source_session_sha256':sha(v1/'SESSION.json'),
        'official_training_source_hashes':s['official_training_source_hashes'],'local_only':True,
        'reused_development_outer':True,'confirmation_not_opened':True,'query_targets_physically_absent':True,
        'no_new_teachers_cached_audited_views_reused':True,'deployment_Iron_unchanged':True,'combined_absolute_score_computed':False})
    print(f'Frozen {len(jobs)} nuisance-state refits and actual history controls; FIT-only teacher-domain identity and inner-only choices',flush=True)
