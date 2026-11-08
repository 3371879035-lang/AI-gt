"""Warm, numeric-only R17 replay. No reference CSV or inverse direction is read."""
from pathlib import Path
from time import perf_counter
import os,sys,csv,json
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
import numpy as np
from scipy.optimize import minimize
from concurrent.futures import ThreadPoolExecutor

ROOT=Path('D:/AI钢铁/C17_rebuild/identified_seed170104_20261102')
def input_guard(event,args):
    if event=='open' and isinstance(args[0],str) and Path(args[0]).name in {
        'reference_c17.csv','round17_research_predictions.csv','recovered_directions.npz','c17_cubic_tensor_recovery.npz'}:
        raise RuntimeError('Forbidden training input: '+args[0])
sys.addaudithook(input_guard)
_data=None

def fit_numeric(data,config):
    z,low,inv,target=[data[k] for k in ['z','low','inv','target']]
    mode=config.get('score_mode','raw');eps=config.get('epsilon',0.)
    raw_parameters=config.get('parameterization','unit')=='raw'
    cast_scale=config.get('model_scale_float32',False)
    feature_precision=config.get('feature_precision','float64')
    stage_precision=config.get('stage_precision','float64')
    n=len(z);r=target.copy();rng=np.random.default_rng(170104)
    directions=[];projections=[];scales=[];columns=[];diagnostics=[]
    for stage in range(3):
        energy=r@r
        def objective(v):
            norm=np.linalg.norm(v);u=v if raw_parameters else v/norm;t=z@u
            if feature_precision=='argument_float32':t=t.astype(np.float32)
            raw=t**3
            if feature_precision=='raw_float32':raw=raw.astype(np.float32)
            g=raw-low@(inv@raw)
            jac=3*t[:,None]**2*z;jac-=low@(inv@jac)
            if feature_precision.startswith('normalized_float32'):
                scale=g.std();g=g/scale;jac=jac/scale
            if feature_precision.startswith(('projected_float32','normalized_float32')):
                g=g.astype(np.float32)
                if feature_precision.endswith('_back'):g=g.astype(float)
            num=r@g;den=g@g;d_den=2*jac.T@g;target_energy=energy;add_product=0.
            if mode=='std_float32':
                sd=g.std();cast_sd=float(np.float32(sd));den=n*cast_sd**2
                d_den=2*cast_sd/sd*(jac.T@(g-g.mean()))
            elif mode=='centered':
                gc=g-g.mean();den=gc@gc;d_den=2*jac.T@gc
            elif mode=='mean_atom_epsilon':den+=n*eps
            elif mode=='mean_target_epsilon':target_energy+=n*eps
            elif mode=='mean_product_epsilon':add_product=n*n*eps
            elif mode=='dot_atom_epsilon':den+=eps
            elif mode=='dot_target_epsilon':target_energy+=eps
            elif mode=='dot_product_epsilon':add_product=eps
            denominator=den*target_energy+add_product
            grad=-2*num/denominator*(jac.T@r)+num*num/(denominator**2)*target_energy*d_den
            return -num*num/denominator,grad if raw_parameters else (grad-u*(u@grad))/norm
        starts=rng.normal(size=(3,z.shape[1]));starts/=np.linalg.norm(starts,axis=1)[:,None]
        fits=[minimize(objective,v,jac=True,method='L-BFGS-B',options=dict(maxiter=25,ftol=1e-8,gtol=1e-6)) for v in starts]
        f=min(fits,key=lambda f:f.fun);u=f.x/np.linalg.norm(f.x)
        raw=(z@u)**3;projection=inv@raw;col=raw-low@projection;scale=col.std()
        if cast_scale:scale=float(np.float32(scale))
        col/=scale;columns.append(col);directions.append(u);projections.append(projection);scales.append(scale)
        diagnostics.append(dict(stage=stage,training_direction_objective=float(f.fun),iterations=int(f.nit),success=bool(f.success)))
        a=np.column_stack(columns);aa=a.astype(np.float32) if stage_precision=='design_float32' else a
        gram=aa.T@aa;rhs=aa.T@target
        if stage_precision=='gram_float32':gram=gram.astype(np.float32)
        elif stage_precision=='gram_native_float32':gram=a.astype(np.float32).T@a.astype(np.float32)
        elif stage_precision=='rhs_float32':rhs=rhs.astype(np.float32)
        elif stage_precision=='rhs_native_float32':rhs=a.astype(np.float32).T@target.astype(np.float32)
        co=np.linalg.solve(gram+1000*np.eye(stage+1),rhs)
        if stage_precision=='coef_float32':co=co.astype(np.float32)
        elif stage_precision.startswith('coef_round_'):co=np.round(co,int(stage_precision.rsplit('_',1)[1]))
        pred=aa@co
        if stage_precision=='prediction_float32':pred=pred.astype(np.float32)
        r=target-pred
        if stage_precision=='residual_float32':r=r.astype(np.float32).astype(float)
    coef=np.linalg.solve(a.T@a+3000*np.eye(3),a.T@target)
    return dict(directions=np.array(directions),projections=np.array(projections),scales=np.array(scales),coef=coef),diagnostics

def run(name,configs):
    global _data
    if _data is None:
        with np.load(ROOT/'fixed_training_geometry/context.npz') as f:_data={k:f[k] for k in f.files}
    out=ROOT/name;out.mkdir();start=perf_counter();rows=[]
    def timed_fit(config):
        started=perf_counter();state,diagnostics=fit_numeric(_data,config)
        return state,diagnostics,perf_counter()-started
    with ThreadPoolExecutor(max_workers=2) as pool:fits=list(pool.map(timed_fit,configs))
    for index,(config,(state,diagnostics,fit_seconds)) in enumerate(zip(configs,fits)):
        started=perf_counter()
        d=out/f'candidate_{index:02d}';d.mkdir();np.savez(d/'trained_state.npz',**state)
        zt,lt=_data['z_test'],_data['low_test']
        a=np.column_stack([((zt@u)**3-lt@p)/s for u,p,s in zip(state['directions'],state['projections'],state['scales'])])
        q=a@state['coef'];time_pred=_data['base_time_test']*np.exp(1.5*_data['group_delta_test']-.5*q)
        with (d/'result.csv').open('w',encoding='utf-8',newline='') as f:
            w=csv.writer(f,lineterminator='\n');w.writerow(['sample_id','pred_tap_iron','pred_tap_time_len'])
            w.writerows((sid,f'{iron:.10f}',f'{time:.10f}') for sid,iron,time in zip(_data['sample_ids'],_data['iron_test'],time_pred))
        errors=np.array([a['training_direction_objective'] for a in diagnostics])-[-.00687112949424888,-.0056010756433956315,-.005601248242939457]
        row=dict(directory=str(d),configuration=config,diagnostics=diagnostics,log_errors=errors.tolist(),
            max_log_error=float(abs(errors).max()),seconds=fit_seconds+perf_counter()-started,
            reference_csv_read=False,recovered_directions_used=False)
        (d/'training.json').write_text(json.dumps(row,indent=2),'utf-8');rows.append(row)
    report=dict(seconds=perf_counter()-start,workers=2,retained=rows,training_rows=len(_data['target']),
        reference_csv_read=False,recovered_directions_used=False,geometry_source='Original training features and labels, fixed saved R16; no direction vectors in context.')
    (out/'completed.json').write_text(json.dumps(report,indent=2),'utf-8')
    print(json.dumps(dict(directory=str(out),candidates=len(rows),seconds=report['seconds'],best_log_error=min(r['max_log_error'] for r in rows))),flush=True)
    return rows

if __name__=='__main__':print('READY: numeric-only training; call run(name, configs).',flush=True)
