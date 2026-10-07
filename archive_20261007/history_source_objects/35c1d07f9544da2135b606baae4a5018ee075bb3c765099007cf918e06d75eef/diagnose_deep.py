"""Read-only FIT engineering diagnostics; no optimizer or outer truth is loaded."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import copy,hashlib,json,pickle,sys,time
from pathlib import Path
import numpy as np
import torch
import psutil
BASE=Path('D:/AI+钢铁/research/overnight_breakthrough_20261003')
OUT=BASE/'mechanism_diagnostic'
SRC=BASE/'deep_transformer/snapshot'
sys.path.insert(0,str(SRC))
from common import metric,offline
from column_runtime import state_hash
import deep_model
torch.set_num_threads(1)

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def stats(a):
    a=np.asarray(a,dtype=float).ravel()
    return dict(n=len(a),mean=float(a.mean()),std=float(a.std()),mae_zero=float(np.abs(a).mean()),min=float(a.min()),max=float(a.max()),quantiles=dict(zip(('q01','q10','q50','q90','q99'),np.quantile(a,[.01,.1,.5,.9,.99]).tolist())))
def corr(a,b):
    a=np.asarray(a).ravel();b=np.asarray(b).ravel()
    return float(np.corrcoef(a,b)[0,1]) if a.std()>1e-15 and b.std()>1e-15 else None
def grad_report(net,objective):
    named=[(n,p) for n,p in net.named_parameters() if p.requires_grad]
    gs=torch.autograd.grad(objective,[p for n,p in named],retain_graph=True,allow_unused=True)
    report={}
    for prefix in ('numeric','field','category','decoder','row_blocks','row_norm','columns','column_label','icl_label','icl_blocks','head'):
        found=[g.reshape(-1) for (n,p),g in zip(named,gs) if (n==prefix or n.startswith(prefix+'.')) and g is not None]
        report[prefix]=dict(norm=float(torch.cat(found).norm()) if found else 0.,gradient_tensors=len(found))
    return report,[(n,g.detach()) for (n,p),g in zip(named,gs) if g is not None]

def one_job(mechanism,fold):
    path=BASE/'orchestration/deep_run/results'/f'inner_D_time_{mechanism}_{fold}__to14336'
    r=read(path/'RESULT.json'); curves=read(path/'CURVES.json');events=read(path/'STAGES.json')
    assert r['stage']=='inner' and r['completed_steps']==14336
    for n,h in r['sources'].items():assert sha(SRC/n)==h
    for f,k in [('checkpoint.pkl','checkpoint_sha256'),('model.pkl','model_sha256'),('CURVES.json','curves_sha256'),('STAGES.json','stage_events_sha256')]:assert sha(path/f)==r[k]
    packet=pickle.loads((path/'checkpoint.pkl').read_bytes());m=packet['model']
    before=state_hash(m.net.state_dict());assert before==packet['latest_parameter_sha256']
    assert set(m.fit_ids).isdisjoint(set(m.query_ids));assert np.array_equal(m.memory_ids,np.sort(m.fit_ids))
    expected_target=(m.memory_y[:,1:2]-m.memory_x[:,23:24])/m.unit[1]
    expected_labels=(m.memory_y[:,1:2]-m.baseline[1])/m.unit[1]
    assert np.array_equal(m.training_target.numpy(),expected_target.astype(np.float32))
    assert np.array_equal(m.memory_target.numpy(),expected_labels.astype(np.float32))
    q=np.arange(32);s=np.arange(32,128)
    assert set(m.memory_ids[q]).isdisjoint(set(m.memory_ids[s]))
    m.net.train();val,aux,diag=m.episode(q,s)
    mae=(val-m.training_target[q]).abs().mean()
    mae_grad,gm=grad_report(m.net,mae);aux_grad,ga=grad_report(m.net,aux)
    with torch.no_grad():
        decoded=m.decode(m.memory_x[q],val.detach().numpy())
        physical=float(np.abs(decoded[:,1]-m.memory_y[q,1]).mean()/m.unit[1])
    ga=dict(ga);products=[]
    for n,g in gm:
        if n in ga:products.append(float((g*ga[n]).sum()))
    m.net.eval()
    with torch.no_grad():
        # Complete FIT route includes 64-row exclusion, exactly the recorded definition.
        fv=m.fit_values().numpy();fit=m.decode(m.memory_x,fv);fixed_metric=metric(m.memory_y,fit)
        assert all(abs(fixed_metric[k]-r['latest_fit_metrics'][k])<1e-12 for k in fixed_metric)
        panels=m.panel_indices(m.memory_ids[q]);manual=[]
        for p in panels:
            assert set(m.memory_ids[p.numpy()]).isdisjoint(set(m.memory_ids[q]))
            manual.append(m.episode(q,p)[0])
        manual_value=torch.stack(manual).mean(0)
        raw=m.raw_query(m.memory_x[q],m.memory_ids[q]);manual_error=float((manual_value-raw).abs().max())
        single=m.raw_query(m.memory_x[q[:1]],m.memory_ids[q]);group_error=float((single-raw[:1]).abs().max())
        changed=m.memory_x[q].copy();changed[:,22:24]*=1.234
        raw_changed=m.raw_query(changed,m.memory_ids[q]);parent_slot_raw_error=float((raw_changed-raw).abs().max())
        stochastic=[];rng=np.random.default_rng(8303)
        eligible=np.setdiff1d(np.arange(len(m.memory_ids)),q)
        for _ in range(8):
            support=rng.choice(eligible,size=96,replace=False)
            stochastic.append(m.episode(q,support)[0].numpy())
        stochastic=np.stack(stochastic)
        sy=m.memory_target[s]; normal=m.episode(q,s)[0]
        zero=m.net(m.memory_z[q],m.memory_cat[q],m.memory_z[s],m.memory_cat[s],torch.zeros_like(sy),mechanism)[0]
        shuffled=m.net(m.memory_z[q],m.memory_cat[q],m.memory_z[s],m.memory_cat[s],sy.flip(0),mechanism)[0]
        residual=m.net(m.memory_z[q],m.memory_cat[q],m.memory_z[s],m.memory_cat[s],m.training_target[s],mechanism)[0]
        sy_sensitivity=dict(zero_mae=float((normal-zero).abs().mean()),shuffle_mae=float((normal-shuffled).abs().mean()),residual_label_probe_mae=float((normal-residual).abs().mean()),interpretation='Forward sensitivity only; substituting labels was not trained and is not a candidate improvement.')
        recon_linear=m.net.decoder.weight@m.net.numeric.weight
        recon_bias=m.net.decoder.bias[None]+(m.net.numeric.bias[None]+m.net.field[:21])@m.net.decoder.weight.T
        recon=dict(linear_identity_max_error=float((recon_linear-torch.eye(3)).abs().max()),field_offset_max_error=float(recon_bias.abs().max()))
    latest=curves[-1];initial=curves[0];selected=next(c for c in curves if c['step']==r['selected_steps'])
    small_fields=('FIT_MAE','auxiliary','row_attention_gradient_norm','feature_attention_gradient_norm','column_gradient_norm','label_gradient_norm','energy_before','energy_after','PC_movement')
    segments=[]
    for a,b in ((1,320),(8193,10240),(12289,14336)):
        e=[t for t in events if a<=t['step']<=b]
        segments.append(dict(from_step=a,to_step=b,count=len(e),mean={k:float(np.mean([t[k] for t in e])) for k in small_fields if e and k in e[0]}))
    # Exact unchanged in-memory parameter state; no optimizer was instantiated or called.
    assert state_hash(m.net.state_dict())==before
    assert sha(path/'checkpoint.pkl')==r['checkpoint_sha256']
    return dict(id=r['id'],artifact=str(path),source_hashes=r['sources'],checkpoint_sha256=r['checkpoint_sha256'],data_sha256=r['data_sha256'],model_sha256=r['model_sha256'],curve_sha256=r['curves_sha256'],stage_events_sha256=r['stage_events_sha256'],
      immutable_checks=dict(source_hash_exact=True,checkpoint_file_unchanged=True,network_parameters_unchanged=True,outer_truth_read=False,optimizer_called=False),
      completed_steps=14336,selected_steps=r['selected_steps'],fit_rows=len(m.memory_ids),query_rows=len(m.query_ids),unit=m.unit.tolist(),
      target_stats=stats(expected_target),support_absolute_centered_label_stats=stats(expected_labels),prediction_correction_stats=stats(fv),correction_target_correlation=corr(fv,expected_target),
      constant_median_residual_normalized_risk=float(np.mean(np.abs(expected_target-np.median(expected_target)))),zero_residual_normalized_risk=float(np.abs(expected_target).mean()),latest_fixed_panel_fit_risk=float(np.abs(fit[:,1]-m.memory_y[:,1]).mean()/m.unit[1]),
      curves=[{k:c[k] for k in ('step','training','selection','auxiliary','energy_before','energy_after','PC_movement','context_entropy','floor_fraction') if k in c} for c in curves],stage_segment_summaries=segments,
      gradient_engineering=dict(query_count=32,support_count=96,FIT_query_support_ids_disjoint=True,mae=float(mae.detach()),auxiliary=float(aux.detach()),weighted_auxiliary=float(aux.detach())*.01,physical_normalized_MAE=physical,normalized_risk_identity_absolute_error=abs(physical-float(mae.detach())),MAE_gradients=mae_grad,auxiliary_gradients=aux_grad,MAE_aux_gradient_dot=float(sum(products))),
      interface_checks=dict(manual_two_panel_vs_raw_max_error=manual_error,query_group_max_error=group_error,parent_slots_raw_output_max_error=parent_slot_raw_error,query_and_all_context_ids_excluded=True,panel_count=len(panels),train_support96_evaluation_support96=True,FIT_diagnostic_query_exclusion64_training_query32=True,support_roles='FIT targets only, query rows excluded from every support panel; actual query IDs are disjoint from FIT memory'),
      context_sensitivity=dict(random8panel_output_within_query_std_mean=float(stochastic.std(0).mean()),random8panel_vs_fixed_mean_absolute=float(np.abs(stochastic-raw.numpy()[None]).mean()),**sy_sensitivity),
      feature_autoencoder_linear_reconstruction=recon,
      target_interface=dict(training='(FIT trueTime - lawful FIT OOF parentTime)/FIT mean trueTime',support_label='(FIT trueTime - FIT median trueTime)/FIT mean trueTime',raw_feature_input='Official22 only; both parent slots are physically absent from encoder',output='query parentTime + predicted residual * FIT mean trueTime',same_risk_before_floor=True,floor_fraction=float((fit<=1e-6).mean()),selected_latest_parameter_hashes_equal=packet['latest_parameter_sha256']==packet['selected_parameter_sha256']))

def main():
    OUT.mkdir(parents=True,exist_ok=True);p=psutil.Process()
    write(OUT/'DIAGNOSTIC_DRIVER.json',dict(pid=p.pid,created=p.create_time(),exe=p.exe(),cmdline=p.cmdline(),source_sha256=sha(__file__),scope='No training, optimizer, outer truth, external data, or checkpoint mutation'))
    offline();started=time.time();rows=[]
    for mechanism in ('row_only','induced_column','query_scaling_pc'):
        for fold in ('dev0','dev1','dev2'):
            rows.append(one_job(mechanism,fold));write(OUT/'DEEP_ENGINEERING_PARTIAL.json',dict(jobs=rows))
            print(rows[-1]['id']+' checked',flush=True)
    write(OUT/'DEEP_ENGINEERING.json',dict(scope='Read-only latest14336 completed inner checkpoint diagnostics',jobs=rows,elapsed_seconds=time.time()-started,source_sha256=sha(__file__),outer_truth_read=False,optimizer_instantiated=False,checkpoint_mutation=False))
if __name__=='__main__':main()
