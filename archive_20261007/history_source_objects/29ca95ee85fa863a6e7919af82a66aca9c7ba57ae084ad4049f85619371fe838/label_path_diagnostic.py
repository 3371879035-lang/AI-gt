"""Read-only FIT-only label-path algebra; no optimizer or external truth opened."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import hashlib,json,pickle,sys,time
from pathlib import Path
import numpy as np
import psutil
import torch

ROOT=Path(__file__).resolve().parent.parent
OUT=Path(__file__).resolve().parent

def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(name,value):
    (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
def rms(x): return float(x.detach().double().square().mean().sqrt())

def labelled_algebra(net,qz,qcat,sz,scat,sy):
    """The frozen row_only forward with sy.detach removed ONLY for a sensitivity test."""
    m,ma,_=net.tokens(sz,scat,False)
    q,qa,_=net.tokens(qz,qcat,False)
    feat=m
    before=m+net.column_label(sy)[:,None,:]
    m=net.compress(before)
    col=m
    m=m+net.icl_label(sy)
    preicl=m
    q=net.compress(q)
    qfeature=q
    stages=[('pre_icl',m)]
    for index,block in enumerate(net.icl_blocks):
        old=m
        newm,_=block(old[None],old[None],'plain')
        newq,_=block(q[None],old[None],'plain')
        m,q=newm[0],newq[0]
        stages.append(('post_icl_'+str(index),m))
    val=net.head(q)
    return val,.5*(qa+ma),dict(feature_tokens=feat,column_label_embedding=net.column_label(sy),
        icl_label_embedding=net.icl_label(sy),column_labelled_tokens=before,
        compressed_labelled_rows=col,pre_icl_rows=preicl,query_feature_rows=qfeature,
        head_input=q,head_normalized=net.head[0](q),stages=stages)

def panel(net,qz,qcat,sz,scat,sy,target,unit):
    net.eval()
    with torch.no_grad():
        original,aux,_=net(qz,qcat,sz,scat,sy,'row_only')
        value,_,state=labelled_algebra(net,qz,qcat,sz,scat,sy)
        if not torch.equal(original,value): raise ValueError('Sensitivity algebra changed forward')
        perm=torch.roll(sy,1,0)
        bad,_,badstate=labelled_algebra(net,qz,qcat,sz,scat,perm)
        zero,_,zerostate=labelled_algebra(net,qz,qcat,sz,scat,torch.zeros_like(sy))
        reflected,_,_=labelled_algebra(net,qz,qcat,sz,scat,-sy)
        shift=float(sy.std(unbiased=False))
        shifted,_,_=labelled_algebra(net,qz,qcat,sz,scat,sy+shift)
        response=rms(bad-value)
        err=float((value-target).abs().mean())
        wrongerr=float((bad-target).abs().mean())
        state_path={k:dict(state_rms=rms(v),shuffled_label_state_difference_rms=rms(badstate[k]-v),
            zero_label_state_difference_rms=rms(zerostate[k]-v))
            for k,v in state.items() if isinstance(v,torch.Tensor)}
        label_sd=float(sy.std(unbiased=False))
        effects=dict(support_label_sd=label_sd,FIT_target_sd=float(target.std(unbiased=False)),
            correct_prediction_rms=rms(value),correct_prediction_std=float(value.std(unbiased=False)),
            correct_prediction_range=float(value.max()-value.min()),permuted_output_difference_rms=response,
            permuted_output_difference_Time_units=response*unit,
            permuted_response_over_support_label_sd=response/max(label_sd,1e-30),
            zero_label_output_difference_rms=rms(zero-value),reflected_label_output_difference_rms=rms(reflected-value),
            common_one_sd_shift_output_difference_rms=rms(shifted-value),correct_FIT_MAE=err,
            permuted_FIT_MAE=wrongerr,wrong_minus_correct_MAE=wrongerr-err,
            margin_hinge=max(0.,.001+err-wrongerr),auxiliary_loss=float(aux),
            direct_forward_exact=True,state_path=state_path)
    # Direct data Jacobian, after value-exact algebra check; not the optimizer graph.
    label=sy.detach().clone().requires_grad_(True)
    pred,_,_=labelled_algebra(net,qz[:8],qcat[:8],sz,scat,label)
    jac=[]
    for j in range(len(pred)):
        jac.append(torch.autograd.grad(pred[j,0],label,retain_graph=j<len(pred)-1)[0].detach().reshape(-1))
    jac=torch.stack(jac)
    sv=torch.linalg.svdvals(jac.double())
    energy=sv.square().sum()
    effects['label_Jacobian']=dict(query_rows=len(pred),support_rows=len(label),
        entry_RMS=rms(jac),mean_row_L1=float(jac.abs().sum(1).mean()),
        mean_row_L2=float(jac.square().sum(1).sqrt().mean()),
        mean_row_sum=float(jac.sum(1).mean()),max_absolute_entry=float(jac.abs().max()),
        dominant_singular_energy_fraction=float(sv[0].square()/energy) if float(energy)>0 else 0.,
        mean_effective_absolute_influence_support_rows=float((jac.abs().sum(1).square()/jac.square().sum(1).clamp_min(1e-30)).mean()),
        mean_relative_nonuniformity_over_support_columns=float((jac-jac.mean(1,keepdim=True)).square().mean(1).sqrt().div(jac.square().mean(1).sqrt().clamp_min(1e-30)).mean()),
        exact_shift_equivariant_direct_vote_reference_row_sum=1.,
        frozen_original_detaches_label_inputs=True,
        diagnostic_removes_detach_only_for_data_sensitivity=True)
    qinput=qz.detach().clone().requires_grad_(True)
    query_value,_,_=labelled_algebra(net,qinput,qcat,sz,scat,sy)
    gj=torch.autograd.grad(query_value.sum(),qinput)[0].detach().reshape(len(qinput),-1)
    effects['FIT_scaled_query_input_Jacobian']=dict(continuous_dimensions=gj.shape[1],
        mean_row_L1=float(gj.abs().sum(1).mean()),mean_row_L2=float(gj.square().sum(1).sqrt().mean()),
        maximum_absolute_entry=float(gj.abs().max()),query_rows_have_no_cross_query_forward_coupling=True)
    # FIT primary/aux gradients, no .backward(), optimizer or parameter changes.
    pars=dict(net.named_parameters())
    keys=['numeric.weight','column_label.weight','icl_label.weight','head.3.weight']
    vals=[pars[k] for k in keys]
    value,aux,_=net(qz,qcat,sz,scat,sy,'row_only')
    primary=(value-target).abs().mean()
    grads=torch.autograd.grad(primary,vals,retain_graph=True,allow_unused=True)
    auxgrads=torch.autograd.grad(.01*aux,vals,allow_unused=True)
    effects['FIT_gradient_norms']={k:dict(primary=0. if a is None else float(a.norm()),
        weighted_label_free_auxiliary=0. if b is None else float(b.norm()))
        for k,a,b in zip(keys,grads,auxgrads)}
    return effects

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    p=psutil.Process(os.getpid())
    write('DIAGNOSTIC_DRIVER.json',dict(pid=p.pid,created=p.create_time(),exe=p.exe(),cmdline=p.cmdline(),
        source=digest(__file__),scope='FIT-only algebra; zero optimizer; zero query/outer truth'))
    started=time.monotonic()
    session=json.loads((ROOT/'SESSION.json').read_text(encoding='utf-8'))
    state=json.loads((ROOT/'STATE.json').read_text(encoding='utf-8'))
    for name,h in session['sources'].items():
        if digest(ROOT/'snapshot'/name)!=h: raise ValueError('Frozen source '+name)
    sys.path.insert(0,str(ROOT/'snapshot'))
    from column_runtime import state_hash
    from association_model import main_state_hash
    torch.set_num_threads(1)
    rows=[]
    for jid,job in sorted(state['jobs'].items()):
        final=Path(job['last_result'])
        if digest(final)!=job['last_RESULT_sha256']: raise ValueError('Final RESULT')
        best=Path(job['best_source_result'])
        if digest(best)!=job['best_source_RESULT_sha256']: raise ValueError('Best RESULT')
        for role,resultpath in [('external_selected',best),('completed_endpoint',final)]:
            result=json.loads(resultpath.read_text(encoding='utf-8'))
            if result['sources']!=session['sources']: raise ValueError('Source result binding')
            packet=Path(job['base_job']['data'])
            if digest(packet)!=result['data_sha256']: raise ValueError('Packet binding')
            modelpath=resultpath.parent/'model.pkl'
            if digest(modelpath)!=result['model_sha256']: raise ValueError('Model binding')
            model=pickle.loads(modelpath.read_bytes())
            d=dict(np.load(packet,allow_pickle=False))
            if set(d)!={'fit_x','fit_y','fit_ids','query_x','query_ids'}:raise ValueError('Blind packet schema')
            if set(d['fit_ids'])&set(d['query_ids']):raise ValueError('FIT/query role')
            order=np.argsort(d['fit_ids'],kind='stable')
            if not np.array_equal(model.memory_ids,d['fit_ids'][order]):raise ValueError('Actual FIT IDs')
            if not np.array_equal(model.memory_x,d['fit_x'][order],equal_nan=True):raise ValueError('Actual FIT features')
            if not np.array_equal(model.memory_y,d['fit_y'][order]):raise ValueError('Actual FIT labels')
            expected=(model.memory_y[:,1:2]-model.memory_x[:,23:24])/model.unit[1]
            if not np.array_equal(model.memory_target.numpy(),expected.astype(np.float32)):raise ValueError('Residual support role')
            prehash=state_hash(model.net.state_dict())
            if prehash!=result['latest_parameter_sha256']:raise ValueError('Actual saved state')
            # TWO label-blind seeded distinct panels, entirely FIT; all outputs stay aggregate.
            rng=np.random.default_rng(20261003)
            panels=[]
            for k in range(2):
                ids=rng.permutation(len(model.memory_ids));q,s=ids[:32],ids[32:128]
                if set(model.memory_ids[q])&set(model.memory_ids[s]):raise ValueError('Panel role')
                panels.append(panel(model.net,model.memory_z[q],model.memory_cat[q],model.memory_z[s],model.memory_cat[s],
                    model.memory_target[s],model.training_target[q],float(model.unit[1])))
            if state_hash(model.net.state_dict())!=prehash or digest(modelpath)!=result['model_sha256']:raise ValueError('State mutation')
            rows.append(dict(fold=result['fold'],role=role,step=result['completed_steps'],RESULT=str(resultpath),
                RESULT_sha256=digest(resultpath),model_sha256=result['model_sha256'],data_sha256=result['data_sha256'],
                full_FIT_rows=len(model.memory_ids),two_diagnostic_FIT_panels=panels,parameter_state_unchanged=True))
    report=dict(schema='FIT_only_support_label_path_diagnosis_v1',sources=session['sources'],models=rows,
        optimizer_steps=0,training_replayed=False,query_truth_opened=False,outer_truth_opened=False,
        original689_opened=False,metric_only_packet_opened=False,external_selection_loss_opened=False,
        external_selection_metadata_used_only_to_locate_existing_selected_model=True,
        causality_limit='Output sensitivity and gradients do not establish the cause of validation failure.',
        privacy='Aggregate only; no row values, tensors, gradients, IDs or predictions exported.',
        elapsed_seconds=time.monotonic()-started)
    write('LABEL_PATH_DIAGNOSTIC.json',report)
    write('DIAGNOSTIC_COMPLETED.json',dict(report_sha256=digest(OUT/'LABEL_PATH_DIAGNOSTIC.json'),models=len(rows),
        source_sha256=digest(__file__),optimizer_steps=0))
    print(json.dumps(dict(models=len(rows),elapsed_seconds=report['elapsed_seconds'],report=str(OUT/'LABEL_PATH_DIAGNOSTIC.json'))))

if __name__=='__main__':
    try:main()
    except Exception:
        import traceback
        write('DIAGNOSTIC_FAILED.json',dict(traceback=traceback.format_exc()))
        raise
