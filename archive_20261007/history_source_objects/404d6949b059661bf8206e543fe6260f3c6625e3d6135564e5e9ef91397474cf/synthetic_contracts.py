import os,sys,json,subprocess,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
import corruption_origin as m
import numpy as np,torch
def run():
    rng=np.random.default_rng(9);names=['f'+str(j) for j in range(21)]+['spout_no'];x=rng.normal(size=(64,22));x[:,1]=x[:,0]+.05*rng.normal(size=64);x[:,21]=rng.integers(1,3,64);q=x[:16].copy();q[:,21]=99;parent=np.full((64,2),100.);qp=parent[:16].copy();y=parent.copy();y[:,1]=120+6*x[:,0]-3*x[:,2];inner=y[:16].copy();results={};checks=[]
    for arm in ('aligned','shuffled'):
        c=dict(arm=arm,pretrain_epochs=3,max_epochs=3,patience=3)
        out=m.fit_predict(c,x,y,parent,q,qp,names,17,selection_y=inner);model=out['model'];results[arm]=out
        assert np.isfinite(out['prediction']).all() and (out['prediction']>0).all();assert np.array_equal(out['prediction'][:,0],qp[:,0]);checks.extend([arm+'_finite',arm+'_Iron'])
        changed=qp.copy();changed[:,1]*=9;assert np.array_equal(model.predict(q,changed),out['prediction']);checks.append(arm+'_parent_Time_independent')
        assert np.allclose(np.vstack([model.predict(q[i:i+1],qp[i:i+1]) for i in range(len(q))]),out['prediction'],atol=1e-5,rtol=0);checks.append(arm+'_batch_tolerance')
        path=HERE/(arm+'_synthetic.pt');model.save(path);assert np.array_equal(m.Model.load(path).predict(q,qp),out['prediction']);checks.append(arm+'_same_cold')
        np.save(HERE/'synthetic_q.npy',q);np.save(HERE/'synthetic_parent.npy',qp)
        command="import corruption_origin as m,numpy as np;from pathlib import Path;p=Path(__file__).parent;np.save(p/'fresh.npy',m.Model.load(p/"+repr(path.name)+").predict(np.load(p/'synthetic_q.npy'),np.load(p/'synthetic_parent.npy')))"
        script=HERE/'fresh_cold.py';script.write_text(command,encoding='utf-8');cp=subprocess.run([sys.executable,'-X','utf8','-B',str(script)],capture_output=True,text=True);assert cp.returncode==0,cp.stderr;assert np.array_equal(np.load(HERE/'fresh.npy'),out['prediction']);checks.append(arm+'_fresh_cold')
        ref=m.fit_predict(c,x,y,parent,q,qp,names,17,selected_settings=out['selected_settings']);assert np.array_equal(ref['prediction'],out['prediction']);checks.append(arm+'_own_refit_exact')
        mutated=y.copy();mutated[:,1]+=30;alt=m.fit_predict(c,x,mutated,parent,q,qp,names,17,selection_y=inner);assert alt['pretrain_hash']==out['pretrain_hash'];checks.append(arm+'_pretraining_target_independent')
        assert all(r['targets_used'] is False and r['query_rows_used']==0 for r in out['pretraining_curves']);assert out['pretraining_curves'][-1]['encoder_gradient_norm_max']>0;checks.append(arm+'_active_fit_only_pretraining')
    a,b=results['aligned'],results['shuffled'];assert a['initial_hash']==b['initial_hash'];assert [r['corrupted_sha256'] for r in a['pretraining_curves']]==[r['corrupted_sha256'] for r in b['pretraining_curves']];checks.append('paired_init_and_corruption')
    assert a['pretrain_hash']!=b['pretrain_hash'];assert a['curves'][0]['fit_time_mae_min']==b['curves'][0]['fit_time_mae_min'];checks.append('representation_changes_equal_zerohead_origin')
    assert all(r['actual_mask_prevalence']==r['supervision_mask_prevalence'] for r in b['pretraining_curves']);checks.append('shuffled_marginal_preservation')
    prep=m.Prep(x,names);z=prep.transform(x);corrupt,labels,donors=m.corrupt(z,np.random.default_rng(12));assert np.array_equal(labels[:,:21],(z[:,:21]!=corrupt[:,:21]).astype(np.float32));assert np.array_equal(labels[:,21],np.any(z[:,21:]!=corrupt[:,21:],1));assert donors.min()>=0 and donors.max()<len(z);checks.append('exact_collision_corrected_masks_fit_donors')
    torch.manual_seed(2);net=m.Net(prep.dim);tx=torch.from_numpy(corrupt);truth=torch.from_numpy(z);lab=torch.from_numpy(labels);loss,*_=m.reconstruction(net,tx,truth,lab);loss.backward();param=net.encoder[0].weight;idx=np.unravel_index(int(param.grad.abs().argmax()),param.shape);analytic=float(param.grad[idx]);old=float(param[idx]);h=1e-3
    with torch.no_grad():param[idx]=old+h
    plus=float(m.reconstruction(net,tx,truth,lab)[0].detach())
    with torch.no_grad():param[idx]=old-h
    minus=float(m.reconstruction(net,tx,truth,lab)[0].detach())
    with torch.no_grad():param[idx]=old
    fd=(plus-minus)/(2*h);assert abs(fd-analytic)<3e-4;checks.append('pretraining_encoder_gradient_FD')
    for config,seed,settings in [({},True,None),({'pretrain_epochs':41},1,None),({'arm':'bad'},1,None),({},1,{**m.DEFAULTS,'epochs':True})]:
        try:m.validate(config,seed,settings)
        except ValueError:continue
        raise AssertionError('guard')
    checks.append('finite_seed_config_epoch_guards')
    report=dict(status='PASS',contracts=checks,count=len(checks),synthetic_fit_calls=6,synthetic_pretraining_epochs=18,synthetic_supervised_epoch_cap=18,actual_fit_calls=0,FD=dict(analytic=analytic,finite_difference=fd,error=abs(fd-analytic)),benefit_claim=False)
    (HERE/'SYNTHETIC_REPORT.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report))
if __name__=='__main__':run()
