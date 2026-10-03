"""ROOT-gated preparation only. Official decoding never occurs in fit workers."""
import ast, pathlib, zipfile
import common as c
DECODER=pathlib.Path(r'D:\AI+钢铁2\research\20261003_causal_reset\service_objective\teacher_adapter.py')
AUDIT=pathlib.Path(r'D:\AI+钢铁2\research\20261003_causal_reset\reviews\LATENT_POOL_PARENT_ROOT_BOUNDARY_AUDIT.json')
def decoder(np):
    tree=ast.parse(DECODER.read_text('utf-8-sig'))
    body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='selective_targets']
    if len(body)!=1:raise ValueError('Unique inherited selective decoder')
    scope={'np':np,'zipfile':zipfile};exec(compile(ast.Module(body=body,type_ignores=[]),str(DECODER),'exec'),scope)
    return scope['selective_targets']
def prepare():
    ready,g=c.gate('prepare',verify_inputs=True);p=c.primitives();guard=c.guard(p);guard.admission();c.native()
    c.write(c.H/'PREPARE_START.json',c.identity(__file__),exclusive=True)
    import numpy as np
    held,native=c.native_check();guard.check()
    data=c.INPUT/'data';parent=data/'parents_w07/dev0';meta=c.read(parent/'metadata.json');audit=c.read(AUDIT)
    if (audit.get('status')!='ROOT_METADATA_BOUNDARY_VERIFIED' or audit.get('failed')
        or audit['metadata_sha256']!=c.sha(parent/'metadata.json') or audit['parent_recipe_hash']!=g['parent_recipe_hash']
        or meta['parent_recipe_hash']!=g['parent_recipe_hash'] or meta.get('full_training_weights_used') is not False):
        raise ValueError('Existing audited same-fold parent; no global OOF slicing')
    with np.load(data/'dataset.npz',allow_pickle=False) as z:x=z['X'].copy();names=z['names'].tolist()
    with np.load(parent/'predictions.npz',allow_pickle=False) as z:
        ids={k:z[k].tolist() for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')}
        parents={s:z[k].copy() for s,k in (('selected','selection_valid_pred'),('refit','valid_pred'))}
    a,b,tr,va=[ids[k] for k in ids]
    if set(a)&set(b) or set(tr)&set(va) or set(a)|set(b)!=set(tr):raise ValueError('Disjoint A/B, TR/VA; exact A+B=TR')
    if x.ndim!=2 or x.shape[1]!=22 or len(names)!=22 or names.count('spout_no')!=1:raise ValueError('Exact raw22 schema')
    if any(type(v)is not int or v<0 or v>=len(x) for group in ids.values() for v in group):raise ValueError('Canonical integer dataset row IDs')
    out={}
    for stage,fitids,qids in (('selected',a,b),('refit',tr,va)):
        boundary=dict(stage=stage,fold='dev0',fit_ids=fitids,query_ids=qids,normalizer_fit_ids=fitids,
                      worker_target_ids=fitids,fields=sorted(c.CAPSULE_KEYS),fit_hash=c.rows_hash(fitids),query_hash=c.rows_hash(qids),
                      trained_targets=['Time'],units={'Iron':'ton','Time':'minute'},teacher_nodes={},teacher_uses=[])
        c.stage_contract(boundary);guard.check()
        raw=decoder(np)(data/'dataset.npz',len(x),fitids)
        time=raw[fitids,1].copy();del raw
        if not np.isfinite(time).all() or (time<=0).any():raise ValueError('Positive raw-minute FIT labels')
        parentpred=parents[stage]
        if parentpred.shape!=(len(qids),2) or not np.isfinite(parentpred).all() or (parentpred<=0).any():raise ValueError('Matched parent predictions')
        path=c.own(c.H/'CAPSULES'/(stage+'.npz'));path.parent.mkdir(exist_ok=True)
        with path.open('xb') as f:np.savez(f,fit_x=x[fitids],fit_time=time,fit_ids=fitids,names=names,query_x=x[qids],query_parent=parentpred,query_ids=qids)
        record=dict(stage_boundary=boundary,capsule_sha256=c.sha(path),science_sha256=c.SCI_HASH,
                    parent_recipe_hash=g['parent_recipe_hash'],parent_stage_hash=c.sha(parent/'metadata.json'),
                    parent_predictions_sha256=c.sha(parent/'predictions.npz'),data_hash=c.sha(data/'dataset.npz'),
                    actual_fit_calls=0,query_truth_in_capsule=False,all_fit_targets_decoded_only=fitids)
        c.write(c.H/'CAPSULES'/(stage+'.json'),record,exclusive=True);out[stage]=c.sha(c.H/'CAPSULES'/(stage+'.json'))
    guard.check();c.write(c.H/'PREPARED.json',dict(status='FIT_ONLY_CAPSULES_READY',capsules=out,actual_fit_calls=0,
            va_targets_decoded=0,selection_b_truth_in_fit_capsule=False,resources=guard.report(),native=native),exclusive=True)
if __name__=='__main__':prepare()
