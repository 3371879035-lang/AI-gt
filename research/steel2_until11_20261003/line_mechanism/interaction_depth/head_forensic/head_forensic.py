"""Same serialized E250 REFIT fixed-basis physical-LAD forensic, not training.

Real-data entry requires a separate human/root authorization after source
review. This file's creation is not that authorization. No selection model is
reconstructed; only the actually saved refit model and its original train_idx
can be investigated. Numerical packages are imported only after one resource
gate by either the real-data entry or the synthetic-contract entry.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import zipfile
from resource_gate import configure_single_thread,check_resources,write_json
from replay_loader import load_replay,sha,EXPECTED

HERE=Path(__file__).resolve().parent
OLD=Path('D:/AI+钢铁2/research/20261002_until22')
SOURCE_HASH='344cd5c1a8e3807b7ece930331844ed66c3aef14476d6202dd5c7e59b41a5735'
MODEL_DIGESTS={'dev0':'f7ad3ab051483baed7eae9e88944fdde110b833923ea417b4e7369fc077d1700',
    'dev1':'6445922ab47cf440d7d0378f3080e5cad5398f4cb679e237b94e34512f008d15'}


def packages():
    # Callers must pass the resource gate before this import boundary.
    global np,torch
    import numpy as np
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def binding(path):return dict(path=str(path),sha256=sha(path))


def read(path):return json.loads(Path(path).read_text('utf-8'))


def metrics(y,p):
    w=abs(y-p).sum(0)/abs(y).sum(0)
    return dict(wmape_iron=float(w[0]),wmape_time=float(w[1]),score=float(100-50*w.sum()),
        mae=abs(y-p).mean(0).tolist())


def fitted_labels_only(dataset,row_ids):
    """Decode only requested C/F-order y.npy rows from NPZ; never materialize y.

    Archive decompression may internally skip earlier bytes; only refit label
    row payloads are decoded as values. No selection/outer prediction NPZ is
    opened and no y[query] operation exists.
    """
    ids=np.asarray(row_ids,dtype=np.int64)
    if ids.ndim!=1 or len(ids)!=len(np.unique(ids)):raise ValueError('Unique refit row IDs required')
    with zipfile.ZipFile(dataset) as archive,archive.open('y.npy') as stream:
        version=np.lib.format.read_magic(stream)
        if version==(1,0):shape,fortran,dtype=np.lib.format.read_array_header_1_0(stream)
        elif version==(2,0):shape,fortran,dtype=np.lib.format.read_array_header_2_0(stream)
        else:raise ValueError('Only reviewed NPY1/2 label headers supported')
        if len(shape)!=2 or shape[1]!=2 or dtype.hasobject or dtype.kind!='f':
            raise ValueError('Expected floating C/F-order y[N,2]')
        if np.any(ids<0) or np.any(ids>=shape[0]):raise ValueError('Refit IDs outside label matrix')
        offset=stream.tell();row_bytes=2*dtype.itemsize;out=np.empty((len(ids),2),dtype=float)
        ordered_positions=np.argsort(ids)
        if fortran:
            # Visit each column monotonically to avoid decompression restarts.
            # Skip bytes of unrequested rows without decoding them as labels.
            for column in range(2):
                for position in ordered_positions:
                    stream.seek(offset+(column*shape[0]+int(ids[position]))*dtype.itemsize)
                    raw=stream.read(dtype.itemsize)
                    if len(raw)!=dtype.itemsize:raise EOFError('Short label cell payload')
                    out[position,column]=np.frombuffer(raw,dtype=dtype,count=1)[0]
        else:
            for position in ordered_positions:
                stream.seek(offset+int(ids[position])*row_bytes)
                raw=stream.read(row_bytes)
                if len(raw)!=row_bytes:raise EOFError('Short label row payload')
                out[position]=np.frombuffer(raw,dtype=dtype,count=2)
    if not np.isfinite(out).all() or np.any(out<=0):raise ValueError('Positive finite refit labels required')
    return out


def expand_basis(model,x):
    """Float64 linearization of old torch32 intermediates; no body changes.

    Original torch32 reduction order is deliberately kept in model.predict
    as the replay control. Moving normalizers into columns changes floating
    arithmetic; difference is measured, never called bitwise reproduction.
    """
    net=model.net
    if net.order!=3 or net.rank!=8:raise ValueError('Only historical E250 order3/rank8 graph')
    net.eval();tx=model.prep.transform(x);design=[[],[]]
    with torch.no_grad():
        for start in range(0,len(tx),128):
            q=net.packets(torch.from_numpy(tx[start:start+128]))
            a=net.packets(net.anchor[None])[0]
            h=torch.nn.functional.gelu(torch.einsum('bfd,tfdh->btfh',q,net.field_w)+net.field_b)
            ha=torch.nn.functional.gelu(torch.einsum('fd,tfdh->tfh',a,net.field_w)+net.field_b)
            main=(h-ha).numpy().astype(float)
            norm=net.mask.sum(-1).sqrt().clamp_min(1).numpy().astype(float)
            main=main*net.mask.numpy()[None,:,:,None]/norm[None,:,None,None]
            terms=[]
            counts=net.mask.sum(-1).long().tolist()
            for j,k in enumerate((2,3)):
                f=torch.tanh(torch.einsum('bfd,tfdr->btfr',q,net.factor_w[j])+net.factor_b[j])
                fa=torch.tanh(torch.einsum('fd,tfdr->tfr',a,net.factor_w[j])+net.factor_b[j])
                f=(f-fa)*net.mask[None,:,:,None]
                s1=f.sum(-2);s2=f.square().sum(-2)
                value=(s1.square()-s2)/2 if k==2 else (s1.pow(3)-3*s1*s2+2*f.pow(3).sum(-2))/6
                combo=torch.tensor([math.sqrt(max(math.comb(n,k),1)) if n>=k else 1. for n in counts],dtype=torch.float32).numpy().astype(float)
                terms.append(value.numpy().astype(float)/math.sqrt(net.rank)/combo[None,:,None])
            for t in range(2):
                design[t].append(np.c_[np.ones(len(q)),main[:,t].reshape(len(q),-1),terms[0][:,t],terms[1][:,t]])
    heads=[np.r_[float(net.bias[t].detach()),net.main_w[t].detach().numpy().reshape(-1).astype(float),
        net.factor_coeff[0,t].detach().numpy().astype(float),net.factor_coeff[1,t].detach().numpy().astype(float)] for t in range(2)]
    return [np.concatenate(v) for v in design],heads


def physical_from_design(model,design,heads):
    return np.column_stack([model.yc[t]+model.ys[t]*(design[t]@heads[t]) for t in range(2)])


def installed_head_prediction(model,x,heads):
    """Serve proposed float64 coefficients through exact original float32 graph.

    Restore every original head tensor afterward; no checkpoint is written.
    """
    net=model.net;original={k:v.detach().clone() for k,v in net.state_dict().items() if k in ('bias','main_w','factor_coeff')}
    h=net.main_w.shape[-1];main_size=22*h
    try:
        with torch.no_grad():
            for t in range(2):
                beta=heads[t]
                if beta.shape!=(1+main_size+2*net.rank,):raise ValueError('Head coordinate count changed')
                net.bias[t]=float(beta[0])
                net.main_w[t].copy_(torch.tensor(beta[1:1+main_size].reshape(22,h),dtype=torch.float32))
                net.factor_coeff[0,t].copy_(torch.tensor(beta[1+main_size:1+main_size+net.rank],dtype=torch.float32))
                net.factor_coeff[1,t].copy_(torch.tensor(beta[1+main_size+net.rank:],dtype=torch.float32))
        return model.predict(x)
    finally:
        with torch.no_grad():
            for k,v in original.items():getattr(net,k).copy_(v)


def exact_lad(a,y,yc,ys):
    from scipy.optimize import linprog,OptimizeWarning
    from scipy.sparse import csr_matrix,hstack,vstack,eye
    import warnings
    a=np.asarray(a,float);y=np.asarray(y,float)
    if a.ndim!=2 or y.shape!=(len(a),) or not np.isfinite(a).all() or not np.isfinite(y).all() or np.any(y<=0) or ys<=0:
        raise ValueError('Finite design and positive physical target required')
    n,d=a.shape;truth=(y-yc)/ys;weight=float(ys/y.mean())
    u,s,vt=np.linalg.svd(a,full_matrices=False)
    threshold=float(np.finfo(float).eps*max(a.shape)*s[0]);rank=int((s>threshold).sum())
    if rank<1:raise ValueError('Empty numerical column space')
    q=u[:,:rank]*math.sqrt(n)
    reconstructed=(u[:,:rank]*s[:rank])@vt[:rank]
    reconstruction=float(abs(a-reconstructed).max())
    if reconstruction>2e-12*max(1,float(abs(a).max())):raise AssertionError('Numerical rank changed design')
    sp=csr_matrix(q);identity=eye(n,format='csr')
    lhs=vstack((hstack((sp,-identity)),hstack((-sp,-identity))),format='csr')
    rhs=np.r_[truth,-truth];cost=np.r_[np.zeros(rank),np.full(n,weight/n)]
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options detected.*',category=OptimizeWarning)
        lp=linprog(cost,A_ub=lhs,b_ub=rhs,bounds=[(None,None)]*rank+[(0,None)]*n,
            method='highs',options={'threads':1,'time_limit':90.,'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    if not lp.success:raise RuntimeError('Uncertified LP '+lp.message)
    alpha=lp.x[:rank];beta=vt[:rank].T@(alpha*math.sqrt(n)/s[:rank])
    normalized=q@alpha;backmapped=a@beta;prediction=yc+ys*normalized
    backmap=float(abs(backmapped-normalized).max())
    residual=normalized-truth;true_cost=float(weight*abs(residual).mean())
    cost_gap=abs(true_cost-float(lp.fun));dual=float(rhs@lp.ineqlin.marginals)
    dual_gap=abs(float(lp.fun)-dual)
    constraint=max(0.,float((lhs@lp.x-rhs).max()))
    stationarity=float(abs(cost-lhs.T@lp.ineqlin.marginals-lp.lower.marginals-lp.upper.marginals).max())
    complementarity=float(abs(lp.ineqlin.marginals*(rhs-lhs@lp.x)).max())
    bound_complementarity=float(abs(lp.lower.marginals[rank:]*lp.x[rank:]).max())
    physical_cost=float(abs(prediction-y).sum()/y.sum())
    checks=dict(primal_cost_consistency=cost_gap,primal_dual_gap=dual_gap,max_constraint_violation=constraint,
        stationarity_max=stationarity,inequality_complementarity_max=complementarity,bound_complementarity_max=bound_complementarity,
        original_design_normalized_backmapping_max=backmap,physical_cost_consistency=abs(physical_cost-true_cost))
    if max(cost_gap,dual_gap,constraint,stationarity,complementarity,bound_complementarity)>1e-7 or backmap>1e-6 or checks['physical_cost_consistency']>1e-10:
        raise AssertionError('LP certificate failed '+json.dumps(checks))
    cert=dict(success=True,solver_status=int(lp.status),solver_message=lp.message,iterations=int(lp.nit),
        objective='Unpenalized physical WMAPE in fixed original CP feature space',solver_physical_WMAPE=float(lp.fun),
        fit_physical_WMAPE=physical_cost,fit_physical_MAE=float(abs(prediction-y).mean()),fit_rows=n,width=d,numerical_column_rank=rank,
        numerical_zero_threshold=threshold,design_reconstruction_max=reconstruction,minimum_retained_singular_value=float(s[rank-1]),
        normalized_head_coefficient_L2=float(np.linalg.norm(beta)),physical_slope_coefficient_L2=float(np.linalg.norm(ys*beta[1:])),
        checks=checks,regularization=0.,internal_functions_frozen=True,not_unrestricted_function_lower_bound=True)
    return beta,prediction,cert


def validate_source_and_paths(fold):
    if fold not in MODEL_DIGESTS:raise ValueError('Only old E250 dev0/dev1 refit artifacts')
    eid='E250_TargetSchemaTensorInteractions__'+fold
    jp=OLD/'jobs'/(eid+'.json');rp=OLD/'results'/(eid+'.json')
    j=read(jp);r=read(rp)
    plan=read(HERE/'SOURCE_PLAN.json')
    planned=plan['historical_worlds'][fold]
    for key,p in (('job',jp),('result',rp)):
        if sha(p)!=planned[key]['sha256']:raise AssertionError('Reviewed historical '+key+' changed')
    if j['root']!=str(OLD).replace('/','\\') or j['job_id']!=eid or r['job_id']!=eid or j['fold']!=fold or r['fold']!=fold:
        raise AssertionError('Job identity/root changed')
    if j['source_hash']!=SOURCE_HASH or r['source_hash']!=SOURCE_HASH or r['status']!='completed':raise AssertionError('Wrong source/result state')
    if j['config']!={'interaction_order':3,'target_schema':'time_recipe'} or j['module']!='tensor_anova.py':raise AssertionError('Not direct historical E250')
    for name,digest in j['source_files'].items():
        if sha(Path(j['source_directory'])/name)!=digest:raise AssertionError('Frozen file changed '+name)
    aggregate=hashlib.sha256(json.dumps(j['source_files'],sort_keys=True).encode()).hexdigest()
    if aggregate!=SOURCE_HASH:raise AssertionError('Source aggregate mismatch')
    for name,digest in EXPECTED.items():
        if j['source_files'][name]!=digest or sha(HERE/'source_replay'/name)!=digest:raise AssertionError('Copied replay file changed')
    dataset=OLD/'data/dataset.npz';protocol=OLD/'data/protocol.json';parent=OLD/'data/parents_w07'/fold
    for p,digest in ((dataset,j['dataset_sha256']),(protocol,j['protocol_sha256']),
        (parent/'predictions.npz',j['parent_prediction_sha256']),(parent/'metadata.json',j['parent_metadata_sha256'])):
        if sha(p)!=digest:raise AssertionError('Bound input changed '+str(p))
    if r['dataset_sha256']!=j['dataset_sha256'] or r['protocol_sha256']!=j['protocol_sha256']:raise AssertionError('Result dataset/protocol mismatch')
    model=OLD/'artifacts'/eid/'model.pt';curves=OLD/'artifacts'/eid/'curves.json'
    if Path(r['model_path'])!=model or Path(r['curves_path'])!=curves:raise AssertionError('Noncanonical artifact paths')
    if sha(model)!=MODEL_DIGESTS[fold] or r['model_sha256']!=MODEL_DIGESTS[fold]:raise AssertionError('Model digest mismatch')
    if sha(curves)!=planned['curves']['sha256']:raise AssertionError('Reviewed refit curves changed')
    c=read(curves)
    if c['selected_settings']!=r['selected_settings'] or c['refit'][-1]['epoch']!=r['selected_settings']['epochs']:
        raise AssertionError('Refit curve/selected setting mismatch')
    return j,r,dataset,protocol,parent,model,curves


def run_fold(fold):
    j,r,dataset,protocol,parent,modelpath,curvepath=validate_source_and_paths(fold)
    proto=read(protocol)
    with np.load(parent/'predictions.npz',allow_pickle=False) as p:
        ix=p['train_idx'].astype(np.int64);outer=p['valid_idx'].astype(np.int64)
        a=p['selection_train_idx'].astype(np.int64);b=p['selection_valid_idx'].astype(np.int64)
    for rows in (ix,outer,a,b):
        if rows.ndim!=1 or len(rows)!=len(np.unique(rows)):raise AssertionError('Duplicate/malformed split')
    if len(np.intersect1d(ix,outer)) or len(np.intersect1d(a,b)) or not np.array_equal(np.sort(np.r_[a,b]),np.sort(ix)):
        raise AssertionError('Original refit boundary invalid')
    split=proto['splits'][fold]
    if not np.array_equal(ix,np.array(split['train'],dtype=np.int64)) or not np.array_equal(outer,np.array(split['valid'],dtype=np.int64)):
        raise AssertionError('Protocol/index refit row order differs')
    with np.load(dataset,allow_pickle=False) as z:
        x=z['X'][ix].astype(float);names=z['names'].tolist()
    y=fitted_labels_only(dataset,ix)
    if names!=proto['feature_names'] or len(names)!=22 or proto['target_names']!=['tap_iron','tap_time_len']:
        raise AssertionError('Field/target order changed')
    graph,common=load_replay();model=graph.TensorANOVAModel.load(modelpath)
    if model.memory_x is not None or model.memory_y is not None or model.config['target_mode']!='direct':raise AssertionError('Unexpected parent/memory graph')
    for key,value in r['selected_settings'].items():
        if key in graph.DEFAULTS and model.config[key]!=value:raise AssertionError('Serialized recipe differs '+key)
    # Verify serialized fit statistics without constructing any new network or
    # optimizing a basis. These are original refit-X/y statistics only.
    prep=common.Preprocessor(x,names,8)
    for key in ('center','scale','knots'):
        if not np.array_equal(getattr(prep,key),getattr(model.prep,key)):raise AssertionError('Serialized refit preprocessing changed '+key)
    if prep.names!=model.prep.names or prep.levels!=model.prep.levels:raise AssertionError('Refit category/schema changed')
    if not np.array_equal(np.median(y,0),model.yc) or not np.array_equal(np.maximum(y.std(0),1e-3),model.ys):raise AssertionError('Refit target normalization changed')
    anchor=prep.transform(x).mean(0).astype('float32')
    if not np.array_equal(anchor,model.net.anchor.numpy()):raise AssertionError('Refit anchor changed')
    fields=[names[i] for i in prep.num_indices]+['spout_no'];mask=np.ones((2,22),dtype='float32')
    mask[1]=[float(v in graph.TIME_FIELDS) for v in fields]
    if not np.array_equal(mask,model.net.mask.numpy()):raise AssertionError('Target mask changed')
    replay=model.predict(x);actual=metrics(y,replay)
    scalar_errors={k:abs(actual[k]-r['train_metrics'][k]) for k in ('wmape_iron','wmape_time','score')}
    mae_error=float(abs(np.array(actual['mae'])-np.array(r['train_metrics']['mae'])).max())
    if max(scalar_errors.values())>1e-9 or mae_error>1e-7:raise AssertionError('Original whole-refit prediction/metric replay failed')
    design,old_heads=expand_basis(model,x);old_linear=physical_from_design(model,design,old_heads)
    linearization_error=abs(old_linear-replay).max(0)
    if linearization_error.max()>1e-3:raise AssertionError('Fixed basis does not reproduce original graph within physical tolerance')
    output=[];new_heads=[];certified=[]
    for t in range(2):
        beta,pred,cert=exact_lad(design[t],y[:,t],float(model.yc[t]),float(model.ys[t]))
        new_heads.append(beta);certified.append(pred)
        original_risk=float(abs(replay[:,t]-y[:,t]).sum()/y[:,t].sum())
        if cert['fit_physical_WMAPE']>float(abs(old_linear[:,t]-y[:,t]).sum()/y[:,t].sum())+1e-7:
            raise AssertionError('Exact head loses original head in same ideal design')
        output.append(dict(target=('Iron','Time')[t],old_original_torch32_WMAPE=original_risk,
            old_original_torch32_MAE=float(abs(replay[:,t]-y[:,t]).mean()),
            old_same_design_float64_WMAPE=float(abs(old_linear[:,t]-y[:,t]).sum()/y[:,t].sum()),
            old_head_L2=float(np.linalg.norm(old_heads[t])),old_linearization_physical_max=float(linearization_error[t]),
            certificate=cert,fit_WMAPE_gap_original_vs_certified=original_risk-cert['fit_physical_WMAPE'],
            optimization_only_not_generalization=True))
    ideal=np.column_stack(certified);served=installed_head_prediction(model,x,new_heads)
    if not np.array_equal(model.predict(x),replay):raise AssertionError('Original model was not restored after serving diagnostic')
    for t in range(2):
        err=abs(served[:,t]-ideal[:,t])
        output[t]['old_torch32_graph_new_head_serving']=dict(finite=bool(np.isfinite(served[:,t]).all()),
            physical_max_error=float(err.max()) if np.isfinite(err).all() else None,
            physical_mean_error=float(err.mean()) if np.isfinite(err).all() else None,
            served_fit_WMAPE=float(abs(served[:,t]-y[:,t]).sum()/y[:,t].sum()) if np.isfinite(served[:,t]).all() else None,
            negative_prediction_count=int((served[:,t]<=0).sum()),coefficient_float32_finite=bool(np.isfinite(new_heads[t].astype('float32')).all()),
            ideal_certificate_is_not_old_executable_checkpoint=True)
    return dict(fold=fold,status='OLD_REFIT_FIXED_BASIS_FORENSIC_COMPLETE',result=binding(OLD/'results'/(j['job_id']+'.json')),
        job=binding(OLD/'jobs'/(j['job_id']+'.json')),source_hash=SOURCE_HASH,model=binding(modelpath),curves=binding(curvepath),
        dataset=binding(dataset),protocol=binding(protocol),index_source=binding(parent/'predictions.npz'),
        refit_rows=len(ix),ordered_refit_row_ids_sha256=hashlib.sha256(ix.astype('<i8').tobytes()).hexdigest(),
        original_train_metrics_verified=actual,metric_replay_errors=dict(scalars=scalar_errors,MAE_max=mae_error),targets=output,
        scope='Only actually serialized old REFIT train rows. Historical inner rows become legitimate refit FIT; no selection/outer query labels decoded separately.',
        selection_checkpoint_recreated=False,query_prediction_archive_opened=False,raw_row_outputs_saved=False,
        new_basis_training=False,new_candidate=False,honest_generalization_evidence=False)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--authorized-real-forensic',action='store_true',help='Use only after separate explicit root authorization; flag itself is not permission.')
    args=parser.parse_args()
    if not args.authorized_real_forensic:raise SystemExit('No real-data action by default. Root must separately authorize after source review.')
    # Fail closed if root-reviewed tool bytes differ from this package manifest.
    plan=read(HERE/'SOURCE_PLAN.json')
    for name,digest in plan['tool_source_files'].items():
        if sha(HERE/name)!=digest:raise AssertionError('Forensic tool source changed '+name)
    configure_single_thread();gate=check_resources()
    if not gate['passed']:
        write_json(HERE/'REAL_FORENSIC_STATUS.json',dict(status='DEFERRED_RESOURCE',resource_gate=gate,real_data_executed=False))
        print(json.dumps(dict(status='DEFERRED_RESOURCE',resource_gate=gate)));return
    packages()
    from threadpoolctl import threadpool_limits
    try:
        with threadpool_limits(limits=1):worlds=[run_fold(fold) for fold in ('dev0','dev1')]
        report=dict(status='OLD_REFIT_FORENSIC_COMPLETE',resource_gate=gate,worlds=worlds,
            scope='Fixed old serialized refit bases and only original refit FIT labels; no new candidate, inner selection, training or generalization result.')
        write_json(HERE/'REAL_FORENSIC_REPORT.json',report)
        print(json.dumps(dict(status=report['status'],report=str(HERE/'REAL_FORENSIC_REPORT.json'))))
    except BaseException as error:
        write_json(HERE/'REAL_FORENSIC_STATUS.json',dict(status='FAILED_CLOSED',resource_gate=gate,error_type=type(error).__name__,
            error=str(error),certified_optimization_gap_claimed=False))
        raise


if __name__=='__main__':main()
