"""Refit already selected paired models; input contains no outer query targets."""
import argparse,os,time,traceback
from pathlib import Path
import numpy as np
from common import read,write,sha,block_network,disjoint
from sensitivity_context_model import SensitivityModel,optimize as optimize_sensitivity
from local_context_model import LocalModel,optimize as optimize_local
from paired_model import PairedModel,optimize
from expert_model import ExpertModel,optimize as optimize_expert
from measurement_model import MeasurementModel,optimize as optimize_measurement
from factor_model import FactorModel,optimize as optimize_factor
from drift_model import DriftModel,optimize as optimize_drift
from joint_model import JointModel,optimize as optimize_joint
from pair_model import PairModel,optimize as optimize_pair
from posterior_model import PosteriorModel,optimize as optimize_posterior
from domain_model import DomainModel,optimize as optimize_domain
from hierarchical_model import HierarchicalModel,optimize as optimize_hierarchical
from adapter import Adapter,optimize as optimize_adapter

FIELDS={prefix+'_'+name for prefix in ('fit','aug') for name in ('x','y','parent','parts','ids','sizes')}
FIELDS.update('query_'+name for name in ('x','parent','parts','ids'))
FIELDS.add('episode_count')
FIELDS.update(prefix+'_sensitivity' for prefix in ('fit','aug','query','e0_query','e0_memory','e1_query','e1_memory','e2_query','e2_memory'))
FIELDS.update(f'e{e}_{prefix}_{name}' for e in range(3) for prefix in ('query','memory') for name in ('x','y','parent','parts','ids','sizes'))

def load_blind(path):
    with np.load(path,allow_pickle=False) as z:
        if set(z.files)!=FIELDS:
            raise ValueError('Unexpected fields: query targets or unaudited inputs forbidden')
        d={k:z[k].copy() for k in FIELDS}
    disjoint(d['fit_ids'],d['query_ids']);disjoint(d['aug_ids'],d['query_ids'])
    if int(d['episode_count'])!=3:raise ValueError('Three nested FIT episodes required')
    lookup={i:k for k,i in enumerate(d['fit_ids'])};covered=[]
    for e in range(3):
        qi=d[f'e{e}_query_ids'];mi=d[f'e{e}_memory_ids'];disjoint(qi,mi)
        if set(qi)|set(mi)!=set(lookup):raise ValueError('Nested episode identities changed')
        covered.extend(qi.tolist())
        for prefix in ('query','memory'):
            ids=d[f'e{e}_{prefix}_ids'];ix=np.array([lookup[i] for i in ids]);disjoint(ids,d['query_ids'])
            for k in ('x','y'):
                if not np.array_equal(d[f'e{e}_{prefix}_{k}'],d['fit_'+k][ix]):raise ValueError('Episode labels/features not official FIT identities')
    if len(covered)!=len(lookup) or set(covered)!=set(lookup):raise ValueError('Episode query partition changed')
    return d

def frozen_refit(graph,d,seed,steps,mix):
    if 'geometry' in graph:
        m=SensitivityModel(graph,d,seed);optimize_sensitivity(m,steps,callback=None,seed=seed);m.mix=mix
        return m,m.predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids'],d['query_sensitivity'])
    if graph['family'] in ('table_product','table_attention','local_posterior'):
        m=LocalModel(graph,d,seed);optimize_local(m,steps,callback=None,seed=seed);m.mix=mix
        return m,m.predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids'])
    if graph['family'].startswith('hierarchical_'):
        m=HierarchicalModel(graph,d,seed);optimize_hierarchical(m,steps,callback=None,seed=seed);m.mix=mix
        return m,m.predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids'])
    if graph['family'].startswith('posterior_'):
        m=PosteriorModel(graph,d,seed);optimize_posterior(m,steps,callback=None,seed=seed);m.mix=mix
        return m,m.predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids'])
    if graph['family'].startswith('domain_'):
        m=DomainModel(graph,d,seed);optimize_domain(m,steps,callback=None,seed=seed);m.mix=mix
        return m,m.predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids'])
    if graph['family'].startswith('pair_'):
        m=PairModel(graph,d,seed);optimize_pair(m,steps,callback=None,seed=seed);m.mix=mix
        return m,m.predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids'])
    if graph['family'].startswith('context'):
        m=Adapter(graph,d,seed);optimize_adapter(m,steps,callback=None,seed=seed);m.mix=mix
        return m,m.predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids'])
    is_joint=graph['family'].startswith('joint_')
    is_expert=graph['family'].startswith('expert_');is_measurement=graph['family'].startswith('measurement_');is_factor=graph['family'].startswith('factor_');is_drift=graph['family'].startswith('drift_')
    model=JointModel if is_joint else (DriftModel if is_drift else (FactorModel if is_factor else (MeasurementModel if is_measurement else (ExpertModel if is_expert else PairedModel))))
    optimizer=optimize_joint if is_joint else (optimize_drift if is_drift else (optimize_factor if is_factor else (optimize_measurement if is_measurement else (optimize_expert if is_expert else optimize))))
    m=model(graph,d,seed);optimizer(m,steps,callback=None,seed=seed);m.mix=mix
    pred=m.predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids'])
    return m,pred

def run(path):
    j=read(path);out=Path(j['out']);out.mkdir(parents=True,exist_ok=True)
    if (out/'RESULT.json').exists() or (out/'FAILED.json').exists():raise RuntimeError('Terminal job')
    fd=os.open(out/'RUN.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd);start=time.monotonic()
    try:
        for name,h in j['sources'].items():
            if sha(Path(__file__).parent/name)!=h:raise ValueError('Frozen source changed')
        if sha(j['data'])!=j['data_sha256']:raise ValueError('Frozen input changed')
        block_network();d=load_blind(j['data'])
        m,pred=frozen_refit(j['graph'],d,j['seed'],j['steps'],j['mix'])
        if not np.isfinite(pred).all() or (pred<=0).any():raise ValueError('Invalid prediction')
        m.save(out/'model.pkl')
        args=[d['query_'+k] for k in ('x','parent','parts','ids')]
        if 'geometry' in j['graph']:args.append(d['query_sensitivity'])
        replay=PairedModel.load(out/'model.pkl').predict(*args)
        if not np.array_equal(pred,replay):raise ValueError('Save/load mismatch')
        np.savez_compressed(out/'prediction.npz',prediction=pred,parent=d['query_parent'],query_ids=d['query_ids'])
        write(out/'RESULT.json',{'status':'completed','id':j['id'],'fold':j['fold'],'role':j['role'],'graph':j['graph'],
            'steps':j['steps'],'mix':j['mix'],'seed':j['seed'],'query_targets_present':False,'no_outer_early_stopping':True,
            'exact_model_replay':True,'prediction_sha256':sha(out/'prediction.npz'),
            'input_sha256':j['data_sha256'],'input_fields':sorted(d),'elapsed_seconds':time.monotonic()-start})
    except Exception:
        write(out/'FAILED.json',{'id':j['id'],'traceback':traceback.format_exc()});raise
    finally:(out/'RUN.lock').unlink(missing_ok=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);run(p.parse_args().job)
