"""Actor-selected fixed projections of saved functions; no optimization."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['OMP_NUM_THREADS']='2';os.environ['MKL_NUM_THREADS']='2'
from pathlib import Path
import json,hashlib,sys,time
import torch,psutil
BASE=Path('/home/ubuntu/ai_gt_gpu_20261003/cross_concept_20261004_v1')
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/'source'))
from concept_engine import ConceptEngine
from state_tools import digest
torch.set_num_threads(2);torch.set_num_interop_threads(2)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,v):p.write_text(json.dumps(v,indent=2),encoding='utf8')
def coefficient_means(e,f):
    with torch.inference_mode():
        h,c=e.model.chart(e.x,e.c);theta=e.model.components(h,c)[2]
        global_mean=theta.mean(0)
        by_spout=torch.stack([theta[e.c==k].mean(0) for k in range(2)])
        assert all(bool((e.c==k).any()) for k in range(2))
    return {'global':global_mean,'spout':by_spout}
def decode(e,concepts,category,theta,kind):
    x=torch.as_tensor(concepts,dtype=torch.float64,device='cuda');c=torch.as_tensor(category,dtype=torch.long,device='cuda')
    ys=[]
    with torch.inference_mode():
        for s in range(0,len(x),128):
            h,cat=e.model.chart(x[s:s+128],c[s:s+128]);t=theta[None] if kind=='global' else theta[cat]
            g=(t*h[:,None,:]).sum(2)+e.model.initial_intercepts+e.model.category_intercepts[:,cat].T.double()
            log=torch.stack([g[:,0]+.35*g[:,1],g[:,1]],1)
            p=(log-e.model.units.log()).clamp(-6,6).exp()*e.model.units;ys.append(p.cpu())
    return torch.cat(ys)
def main():
    p=psutil.Process()
    with (OUT/'DRIVER.json').open('x') as fp:json.dump({'pid':p.pid,'created':p.create_time(),'exe':p.exe(),'cmdline':p.cmdline()},fp)
    freeze=json.loads((OUT/'FREEZE.json').read_text());assert sha(__file__)==freeze['source_sha256']
    c=json.loads((BASE/'CONTRACT.json').read_text());assert sha(BASE/'CONTRACT.json')==freeze['original_source_contract_sha256']
    for n,h in c['source_sha256'].items():assert sha(BASE/'source'/n)==h
    for n,h in c['packet_sha256'].items():assert sha(BASE/'packets'/n)==h
    f=torch.load(BASE/'packets/FIT.pt',weights_only=False,map_location='cpu')
    q=torch.load(BASE/'packets/QUERY_FEATURES.pt',weights_only=False,map_location='cpu')
    assert set(q)=={'schema','scope','ids','concepts','category'} and not set(f['ids'])&set(q['ids'])
    def engine(arm):return ConceptEngine(f['statistics'],f['concepts'],f['category'],f['targets'],f['ids'],arm=arm,seed=741,
        scope_binding={'contract_sha256':sha(BASE/'CONTRACT.json'),'packets':c['packet_sha256']},max_updates=500,device='cuda')
    rows=[];start=time.time();coefficient_file={}
    for arm in 'PCJ':
        report=json.loads((BASE/'runs'/arm/'COMPLETED.json').read_text());e=engine(arm)
        err={}
        for point in report['points']:
            step=point['step'];sp=BASE/'runs'/arm/f'step{step:05d}.pt';pp=BASE/'runs'/arm/f'pred{step:05d}.pt'
            assert sha(sp)==point['state_sha256'] and sha(pp)==point['prediction_sha256']
            e.restore(torch.load(sp,weights_only=False,map_location='cpu'),step);before=digest(e.computational_state())
            original=torch.load(pp,weights_only=False,map_location='cpu')
            fp=e.predict(f['concepts'],f['category']);qp=e.predict(q['concepts'],q['category'])
            assert torch.equal(fp,original['FIT_prediction']) and torch.equal(qp,original['query_prediction'])
            means=coefficient_means(e,f)
            for kind,theta in means.items():
                fitp=decode(e,f['concepts'],f['category'],theta,kind)
                queryp=decode(e,q['concepts'],q['category'],theta,kind)
                if step==0:
                    err[kind]=max(float((fitp-fp).abs().max()),float((queryp-qp).abs().max()))
                    assert err[kind]<=freeze['initial_projection_abs_tolerance']
                else:
                    assert step==500
                    name=f'pred_{arm}_{kind}.pt';torch.save({'FIT_prediction':fitp,'query_prediction':queryp,'query_ids':q['ids']},OUT/name)
                    coefficient_file[arm+'_'+kind]=theta.cpu()
                    rows.append({'arm':arm,'kind':kind,'prediction_file':name,'prediction_sha256':sha(OUT/name),
                        'original_source_contract_sha256':sha(BASE/'CONTRACT.json'),'checkpoint_sha256':sha(sp),
                        'initial_projection_max_abs':err[kind],'saved_decode_exact':True,'all_state_unchanged':digest(e.computational_state())==before})
            assert digest(e.computational_state())==before
        assert time.time()-start<120
    torch.save(coefficient_file,OUT/'COEFFICIENTS.pt')
    dump(OUT/'COMPLETED.json',{'pass':True,'source_sha256':sha(__file__),'freeze_sha256':sha(OUT/'FREEZE.json'),
        'rows':rows,'projection_count':6,'coefficient_sha256':sha(OUT/'COEFFICIENTS.pt'),
        'optimizer_updates':0,'query_targets_present':False,'seconds':time.time()-start})
if __name__=='__main__':
    try:main()
    except Exception:
        import traceback
        dump(OUT/'FAILED.json',{'traceback':traceback.format_exc()});raise
