"""Build full-training adapters from actual, correctly excluded cold teachers."""
from pathlib import Path
import numpy as np
from evidence import ROOT,read,write,sha,checked_load
def prediction(j):
    out=Path(j['out']);r=read(out/'RESULT.json')
    if r['query_targets_present'] or not r['exact_model_replay'] or r['data_sha256']!=j['data_sha256']:raise ValueError('Invalid teacher evidence')
    z=checked_load(out/'prediction.npz',r['prediction_sha256']);inp=checked_load(j['data'],j['data_sha256'])
    if not np.array_equal(z['fit_ids'],inp['fit_ids']) or not np.array_equal(z['query_ids'],inp['query_ids']):raise ValueError('Teacher row identities')
    if set(z['fit_ids'])&set(z['query_ids']):raise ValueError('Teacher query trained on itself')
    return z
def assemble():
    s=read(ROOT/'SESSION.json');recipes=read(ROOT/'FROZEN_RECIPES.json')
    if sha(ROOT/'FROZEN_RECIPES.json')!=s['frozen_recipes_sha256']:raise ValueError('Recipe changed after seeing test')
    tr=checked_load(ROOT/'data/official_train.npz',s['train_sha256']);ids=tr['ids'];n=len(ids);lookup={v:k for k,v in enumerate(ids)}
    jobs={j['id']:j for j in s['teacher_jobs']};testids=checked_load(ROOT/'data/official_test_features.npz',s['test_feature_sha256'])['ids']
    def collect(jobids,targetids,forbidden=()):
        index={v:k for k,v in enumerate(targetids)};p=np.full(len(targetids),np.nan);parts=np.full((len(targetids),8),np.nan);jac=np.full((len(targetids),22),np.nan);sizes=np.zeros(len(targetids));seen=set()
        for jid in jobids:
            j=jobs[jid];z=prediction(j)
            if set(z['fit_ids'])&set(forbidden) or set(z['query_ids'])&set(forbidden):raise ValueError('Episode query entered memory teacher')
            if set(z['fit_ids'])&set(testids):raise ValueError('Official test used as teacher FIT')
            rows=np.array([index[v] for v in z['query_ids']]);assert seen.isdisjoint(rows);seen.update(rows)
            p[rows]=z['prediction'][:,1];parts[rows]=z['functions'];jac[rows]=z['sensitivity'];sizes[rows]=len(z['fit_ids'])
        if seen!=set(range(len(targetids))) or not all(np.isfinite(a).all() for a in (p,parts,jac,sizes)):raise ValueError('Incomplete teacher coverage')
        return p,parts,sizes,jac
    p,parts,sizes,jac=collect([f'fit_oof{k}' for k in range(3)],ids)
    d=dict(fit_x=tr['X'],fit_y=tr['y'][:,1],fit_ids=ids,fit_parent=p,fit_parts=parts,fit_sizes=sizes,fit_sensitivity=jac,episode_count=np.array(3))
    views=[(p,parts,sizes,jac)]
    for c in (2,5):views.append(collect([f'size{c}_{k}' for k in range(c)],ids))
    for key in ('x','y','ids'):d['aug_'+key]=np.concatenate([d['fit_'+key]]*3)
    d['aug_parent']=np.concatenate([v[0] for v in views]);d['aug_parts']=np.concatenate([v[1] for v in views]);d['aug_sizes']=np.concatenate([v[2] for v in views])
    for ep in s['episodes']:
        e=ep['episode'];qrows=np.array(ep['query_indices']);mrows=np.array(ep['support_indices']);qids=ids[qrows];mids=ids[mrows]
        z=prediction(jobs[ep['query_teacher']])
        if not np.array_equal(qids,z['query_ids']) or not np.array_equal(mids,z['fit_ids']):raise ValueError('Query episode teacher identity')
        mp,mb,ms,mj=collect(ep['memory_teachers'],mids,forbidden=qids)
        for prefix,rows,a,b,c,j in [('query',qrows,z['prediction'][:,1],z['functions'],np.full(len(qrows),len(mrows)),z['sensitivity']),('memory',mrows,mp,mb,ms,mj)]:
            for key,value in [('x',tr['X'][rows]),('y',tr['y'][rows,1]),('ids',ids[rows]),('parent',a),('parts',b),('sizes',c),('sensitivity',j)]:d[f'e{e}_{prefix}_{key}']=value
    if any(k.startswith('query_') for k in d) or set(ids)&set(testids):raise ValueError('Full training input contains official test')
    dest=ROOT/'data/full_adaptation_FIT_ONLY.npz';np.savez_compressed(dest,**d)
    sources={p.relative_to(ROOT).as_posix():sha(p) for p in (ROOT/'source/adapters').glob('*.py')};sources['head_worker.py']=sha(ROOT/'head_worker.py');sources['evidence.py']=sha(ROOT/'evidence.py');sources['bounded_geometry.py']=sha(ROOT/'bounded_geometry.py')
    head_jobs=[]
    for c in recipes['candidates']:
        for h in c['heads']:
            jid=c['id']+'_'+h['origin_fold'];head_jobs.append(dict(h,id=jid,candidate=c['id'],script='head_worker.py',data=str(dest),data_sha256=sha(dest),
                out=str(ROOT/'heads'/c['id']/h['origin_fold']),sources=sources,full_train_rows=n))
    write(ROOT/'HEAD_JOBS.json',head_jobs)
    write(ROOT/'TRAINING_DATA_ISOLATION.json',dict(full_train_rows=n,full_training_ids_unique=len(set(ids)),three_paired_teacher_views=3*n,
        adapter_has_external_query_arrays=False,adapter_has_test_ids=False,adapter_has_Iron_targets=False,
        all_20_teacher_inputs_have_no_query_targets=True,all_nested_episode_queries_excluded_from_all_memory_teachers=True,
        all_teacher_outputs_exactly_replay_saved_models=True,fit_sensitivity_origin='actual row-excluding six product experts',
        no_confirmation_evaluation_or_feedback=True,full_refit_not_independent_validation=True,data_sha256=sha(dest),sources=sources))
    print('Actual full FIT-only dataset assembled; 15 frozen model refits prepared',flush=True)
if __name__=='__main__':assemble()
