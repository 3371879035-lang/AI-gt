"""Frozen graph/steps/mix refit. Query targets are not in the input artifact."""
import os
from pathlib import Path
import time,argparse,traceback
import numpy as np
import torch
from torch import nn
from common import read,write,sha,block_network,disjoint
from residual import ResidualModel

def refit(g,data,seed,steps,mix):
    x,y,p,parts,ids=data;m=ResidualModel(g,x,y,p,parts,ids,seed)
    if steps<0 or mix not in (0.,.25,.5,1.):raise ValueError('Frozen setting range')
    if m.net is not None:
        rng=torch.Generator().manual_seed(seed+11)
        opt=torch.optim.AdamW(m.net.parameters(),lr=.001,weight_decay=.01)
        for step in range(1,steps+1):
            m.net.train();ix=torch.randint(len(x),(64,),generator=rng);xx,zz=m.tx[ix],m.ty[ix]
            out,h,direct=m.net.infer(xx,True)
            loss=(out-zz).abs().mean()+.25*(direct-zz).abs().mean()
            if g['head']=='sign_magnitude':
                logits=m.net.head(h);loss=loss+.1*nn.functional.binary_cross_entropy_with_logits(2*logits[:,0],(zz>0).float())
                loss=loss+.1*(nn.functional.softplus(logits[:,1])-zz.abs()).abs().mean()
            if g['pc']:
                reconstruction=m.net.decoder(torch.cat([h,zz[:,None]],1))
                loss=loss+.05*(reconstruction-xx[:,-parts.shape[1]:]).square().mean()
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.net.parameters(),2.);opt.step()
    m.mix=mix;return m

def run(path):
    j=read(path);out=Path(j['out']);out.mkdir(parents=True,exist_ok=True)
    if (out/'RESULT.json').exists() or (out/'FAILED.json').exists():raise RuntimeError('Terminal frozen job')
    fd=os.open(out/'RUN.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd);start=time.monotonic()
    try:
        for n,h in j['sources'].items():
            if sha(Path(__file__).parent/n)!=h:raise ValueError('Source changed')
        if sha(j['data'])!=j['data_sha256']:raise ValueError('Input changed')
        block_network()
        with np.load(j['data'],allow_pickle=False) as z:
            expected={'fit_x','fit_y','fit_parent','fit_parts','fit_ids','query_x','query_parent','query_parts','query_ids'}
            if set(z.files)!=expected:raise ValueError('Outer/query labels must be physically absent')
            a=[z[k].copy() for k in ('fit_x','fit_y','fit_parent','fit_parts','fit_ids')]
            q,qp,parts,qids=[z[k].copy() for k in ('query_x','query_parent','query_parts','query_ids')]
        disjoint(a[-1],qids)
        m=refit(j['graph'],a,j['seed'],j['steps'],j['mix'])
        prediction=m.predict(q,qp,parts,qids);m.save(out/'model.pkl');replay=ResidualModel.load(out/'model.pkl').predict(q,qp,parts,qids)
        if not np.array_equal(prediction,replay) or not np.isfinite(prediction).all():raise ValueError('Prediction/replay failed')
        np.savez_compressed(out/'prediction.npz',prediction=prediction,parent=qp,query_ids=qids)
        write(out/'RESULT.json',{'id':j['id'],'fold':j['fold'],'status':'completed','graph':j['graph'],
            'steps':j['steps'],'mix':j['mix'],'seed':j['seed'],'query_targets_present':False,
            'no_outer_selection_or_early_stopping':True,'teacher_targets_cross_fitted':True,
            'exact_model_replay':True,'data_sha256':j['data_sha256'],'prediction_sha256':sha(out/'prediction.npz'),
            'elapsed_seconds':time.monotonic()-start})
    except Exception:write(out/'FAILED.json',{'id':j['id'],'traceback':traceback.format_exc()});raise
    finally:(out/'RUN.lock').unlink(missing_ok=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);run(p.parse_args().job)
