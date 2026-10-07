"""Own-inner decisions frozen before blind outer refits of lawful pair memory."""
import shutil
from datetime import datetime
from pathlib import Path
import numpy as np
from common import ROOT,read,write,sha
from pair_model import critic as pair_critic
from posterior_model import critic as posterior_critic
from hierarchical_model import critic as hierarchical_critic
from domain_model import critic as domain_critic
from adapter import critic as context_critic
from drift_model import critic as drift_critic
from expert_model import critic as expert_critic
from measurement_model import critic as measurement_critic
from paired_model import critic as paired_critic
from verification_worker import load_blind

def prepare():
    if (ROOT/'SESSION.json').exists():raise FileExistsError('Immutable pair verification')
    base=ROOT.parent;search=base/'hierarchical_posterior_v11';cache=base/'pair_teacher_cache_v8'
    paired=base/'paired_size_v2';expert=base/'expert_origin_v3';measurement=base/'measurement_pc_v4';drift=base/'teacher_drift_v6'
    s=read(search/'SESSION.json');report=read(search/'REPORT.json');old=read(base/'verification_v1/SESSION.json');ready=read(cache/'READY.json')
    if report['status']!='HIERARCHICAL_POSTERIOR_COMPLETED_NEEDS_SUPERVISOR' or ready['status']!='NESTED_OUTER_FIT_MEMORY_TEACHERS_READY':raise ValueError('Incomplete frozen prerequisites')
    previous={stage.name:read(stage/'REPORT.json') for stage in (paired,expert,measurement,drift)}
    coherent=[('coherent_Product_learned_prior_PC',dict(family='hierarchical_product',prior='learned',pc=True)),('coherent_Attention_learned_prior_PC',dict(family='hierarchical_attention',prior='learned',pc=True)),('coherent_Product_zero_prior_PC',dict(family='hierarchical_product',prior='zero',pc=True))]
    context=[('old_ContextAttention',dict(family='context_attention',input='expert_contrast',head='residual',pc=True,curriculum='original')),
             ('old_ContextKernel',dict(family='context_kernel',input='expert_contrast',head='residual',pc=False,curriculum='original'))]
    mean_graph=dict(family='product',input='teacher_level',head='residual',supervision='paired_mean',pc=True)
    choices={};folds=[];unvisited=[]
    for f in old['folds']:
        fold=f['fold'];tree=read(search/'controllers'/f'{fold}_TREE.json');original_tree=read(base/'controllers'/f'{fold}_TREE.json');ptree=read(paired/'controllers'/f'{fold}_TREE.json')
        cs=[('fold_winner',report['folds'][fold]['best_inner'],search)]
        for role,g in coherent+context:
            origin=base if role.startswith('old_') else search;nodes=original_tree if origin==base else tree
            matches=[n for n in nodes if n.get('status')=='completed' and n['graph']==g]
            if matches:cs.append((role,matches[0],origin))
            else:unvisited.append(dict(fold=fold,role=role,graph=g,reason='not trained; choices never fabricated'))
        cs += [('multi_fit_control',previous[paired.name]['folds'][fold]['matched_multi_fit_control'],paired),
               ('paired_mean_control',next(n for n in ptree if n['graph']==mean_graph),paired),
               ('previous_pair_control',read(base/'pair_reference_v8/REPORT.json')['folds'][fold]['best_inner'],base/'pair_reference_v8'),
               ('previous_posterior_control',read(base/'function_posterior_v10/REPORT.json')['folds'][fold]['best_inner'],base/'function_posterior_v10'),
               ('previous_domain_control',read(base/'domain_state_v9/REPORT.json')['folds'][fold]['best_inner'],base/'domain_state_v9'),
               ('previous_expert_control',previous[expert.name]['folds'][fold]['best_inner'],expert),
               ('previous_measurement_control',previous[measurement.name]['folds'][fold]['best_inner'],measurement),
               ('previous_drift_control',previous[drift.name]['folds'][fold]['best_inner'],drift)]
        choices[fold]=[]
        for role,n,origin in cs:
            g=n['graph'];family=g['family'];validate=hierarchical_critic if family.startswith('hierarchical_') else posterior_critic if family.startswith('posterior_') else (domain_critic if family.startswith('domain_') else (pair_critic if family.startswith('pair_') else (context_critic if family.startswith('context') else (drift_critic if family.startswith('drift_') else (expert_critic if family.startswith('expert_') else (measurement_critic if family.startswith('measurement_') else paired_critic))))))
            validate(g);allowed=range(0,301,50)
            if n['selected_steps'] not in allowed and not(family=='context_kernel' and n['selected_steps']==1):raise ValueError('Unproven frozen epoch')
            if n['mix'] not in (0.,.25,.5,1.):raise ValueError('Unproven frozen mix')
            job=n.get('source_job',n['job_id']);origin=base if 'source_job' in n else origin;r=read(origin/'results'/job/'RESULT.json')
            if r['selected_steps']!=n['selected_steps'] or r['mix']!=n['mix'] or not r['exact_model_replay']:raise ValueError('Selection provenance changed')
            choices[fold].append(dict(role=role,graph=g,steps=n['selected_steps'],mix=n['mix'],source_node=n['id'],source_job=job,source_result_sha256=sha(origin/'results'/job/'RESULT.json')))
        cache_fold=next(r for r in ready['folds'] if r['fold']==fold);inp=Path(cache_fold['data'])
        if sha(inp)!=cache_fold['data_sha256'] or not cache_fold['episode_teacher_queries_excluded'] or not cache_fold['outer_query_labels_absent']:raise ValueError('Nested teacher provenance changed')
        load_blind(inp);refs={}
        for name,stage,role in [('previous_Product_PC','verification_v1','previous_Product_PC'),('multi_fit_control','verification_v1','coherent_1'),('previous_fold_winner','verification_v1','fold_winner'),('Product_paired_mean','paired_verification_v2','Product_paired_mean'),('paired_v2_fold_winner','paired_verification_v2','fold_winner'),('previous_expert','expert_verification_v3','fold_winner'),('previous_measurement','measurement_verification_v4','fold_winner'),('previous_factor','factor_verification_v5','fold_winner'),('previous_drift','teacher_verification_v6','fold_winner'),('previous_joint','joint_verification_v7','fold_winner'),('previous_pair','pair_verification_v8','fold_winner'),('previous_domain','domain_verification_v9r2','fold_winner'),('previous_posterior','posterior_verification_v10','fold_winner')]:
            out=base/stage/'results'/f'{fold}_{role}';r=read(out/'RESULT.json')
            if not r['exact_model_replay'] or r['query_targets_present'] or sha(out/'prediction.npz')!=r['prediction_sha256']:raise ValueError('Invalid matched historical output')
            refs[name]=dict(prediction=str(out/'prediction.npz'),sha256=r['prediction_sha256'])
        folds.append(dict(fold=fold,data=str(inp),data_sha256=sha(inp),references=refs,nested_teacher_cache_manifest_sha256=ready['source_manifest_sha256'],original_final=f['original_final'],original_final_sha256=f['original_final_sha256']))
    write(ROOT/'FROZEN_CHOICES.json',dict(choices=choices,unvisited_controls_not_fabricated=unvisited,frozen_at=datetime.now().astimezone().isoformat(),search_report_sha256=sha(search/'REPORT.json'),graphs_epochs_mixes_only_inner_selected=True,outer_truth_not_read=True,no_cross_fold_mean_selects_graph_epoch_or_mix=True))
    sources={p.name:sha(p) for p in ROOT.glob('*.py')};snap=ROOT/'snapshots/frozen';snap.mkdir(parents=True,exist_ok=True)
    for name in sources:shutil.copy2(ROOT/name,snap/name)
    jobs=[]
    for f in folds:
        for c in choices[f['fold']]:
            jid=f"{f['fold']}_{c['role']}";jobs.append(dict(c,id=jid,fold=f['fold'],script='verification_worker.py',out=str(ROOT/'results'/jid),data=f['data'],data_sha256=f['data_sha256'],sources=sources,seed=s['seed']))
    write(ROOT/'FROZEN_JOBS.json',jobs)
    write(ROOT/'SESSION.json',dict(sources=sources,folds=folds,seed=s['seed'],frozen_choices_sha256=sha(ROOT/'FROZEN_CHOICES.json'),frozen_jobs_sha256=sha(ROOT/'FROZEN_JOBS.json'),source_search_manifest_sha256=sha(search/'SESSION.json'),teacher_cache_ready_sha256=sha(cache/'READY.json'),local_only=True,reused_development_outer=True,confirmation_not_opened=True,outer_labels_physically_absent=True,episode_labels_are_only_training_FIT_labels=True,new_nested_memory_teachers=27,query_teachers_reused=9,deployment_Iron_unchanged=True,combined_absolute_score_computed=False))
    print(f'Frozen {len(jobs)} lawful function-posterior refits and actual historical controls',flush=True)
