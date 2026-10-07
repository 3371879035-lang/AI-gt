"""Zero-update FIT-only saved-model diagnosis; no query labels or model selection."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['OMP_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
import torch,psutil
BASE=Path('/home/ubuntu/ai_gt_gpu_20261003/cross_concept_20261004_v1')
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/'source'))
from concept_engine import ConceptEngine
from concept_model import penalties,objective
from state_tools import digest
torch.set_num_threads(2);torch.set_num_interop_threads(2)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')
def vector(loss,params):
    gs=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if g is None else g).detach().double().reshape(-1) for p,g in zip(params,gs)])
def wmape(y,p):return ((p-y).abs().sum(0)/y.abs().sum(0)).tolist()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['gradients','deleted']);a=ap.parse_args()
    lock=OUT/(a.mode+'_DRIVER.json')
    with lock.open('x',encoding='utf8') as fp:
        p=psutil.Process();json.dump({'pid':p.pid,'created':p.create_time(),'exe':p.exe(),'cmdline':p.cmdline(),'source_sha256':sha(__file__)},fp)
    try:
        contract=json.loads((BASE/'CONTRACT.json').read_text())
        for n,h in contract['source_sha256'].items():assert sha(BASE/'source'/n)==h
        assert sha(BASE/'packets/FIT.pt')==contract['packet_sha256']['FIT.pt']
        f=torch.load(BASE/'packets/FIT.pt',weights_only=False,map_location='cpu')
        assert set(f)=={'schema','scope','ids','concepts','category','targets','statistics'} and len(f['ids'])==1468
        deleted=None
        if a.mode=='deleted':
            dm=json.loads((OUT/'DELETED_MANIFEST.json').read_text());assert sha(OUT/'deleted_fit.pt')==dm['sha256']
            deleted=torch.load(OUT/'deleted_fit.pt',weights_only=False,map_location='cpu')
            assert deleted['ids']==f['ids'] and deleted['concepts'].shape==f['concepts'].shape
            assert torch.isfinite(deleted['concepts']).all()
        rows=[]
        for arm in 'PCJ':
            report=json.loads((BASE/'runs'/arm/'COMPLETED.json').read_text())
            for point in report['points']:
                step=point['step'];sp=BASE/'runs'/arm/f'step{step:05d}.pt';assert sha(sp)==point['state_sha256']
                e=ConceptEngine(f['statistics'],f['concepts'],f['category'],f['targets'],f['ids'],arm=arm,seed=741,
                    scope_binding={'contract_sha256':sha(BASE/'CONTRACT.json'),'packets':contract['packet_sha256']},max_updates=500,device='cuda')
                e.restore(torch.load(sp,weights_only=False,map_location='cpu'),step)
                before=digest(e.computational_state())
                pred=e.predict(f['concepts'],f['category'])
                assert wmape(f['targets'],pred)==point['FIT_wmape']
                record={'arm':arm,'step':step,'original_FIT_wmape':point['FIT_wmape'],'checkpoint_sha256':sha(sp)}
                if a.mode=='gradients':
                    params=list(e.model.parameters());gm=gr=gz=None;losses=np.zeros(3)
                    for start in range(0,len(e.x),128):
                        end=min(start+128,len(e.x));w=(end-start)/len(e.x)
                        h,c=e.model.chart(e.x[start:end],e.c[start:end],True)
                        p,g,theta,ratio=e.model.components(h,c)
                        match,zero,jac=penalties(h,g,theta,True)
                        _,mae=objective(arm,p,e.y[start:end],e.model.units,match,zero)
                        vs=[vector(v,params)*w for v in (mae,match,zero)]
                        if gm is None:gm,gr,gz=vs
                        else:gm+=vs[0];gr+=vs[1];gz+=vs[2]
                        losses+=np.array([float(v.detach()) for v in (mae,match,zero)])*w
                    def summary(v):
                        mn=float(gm.norm());rn=float(v.norm())
                        return {'norm':rn,'ratio_to_MAE':rn/mn if mn else None,'cosine_with_MAE':float(torch.dot(v,gm)/(v.norm()*gm.norm())) if rn and mn else None}
                    record.update({'FIT_losses':dict(zip(['normalized_MAE','matching','zero'],losses.tolist())),
                        'MAE_parameter_gradient_norm':float(gm.norm()),'matching_gradient':summary(gr),'zero_gradient':summary(gz),
                        'gradient_scope':'exact fullFIT mean, two saved endpoints; not per-update Adam-preconditioned contribution'})
                else:
                    dp=e.predict(deleted['concepts'],f['category']);d=dp-pred
                    record.update({'deleted_concepts_fixed_intercepts_FIT_wmape':wmape(f['targets'],dp),
                        'prediction_shift_mean_abs':d.abs().mean(0).tolist(),'prediction_shift_max_abs':d.abs().max(0).values.tolist(),
                        'intervention':'only27 conditional-deleted concepts; stored statistics and neural intercepts fixed; not exact native full deletion or deployable crossfit model'})
                assert digest(e.computational_state())==before
                record['all_state_unchanged']=True;rows.append(record)
        dump(OUT/(a.mode+'_COMPLETED.json'),{'pass':True,'mode':a.mode,'rows':rows,'query_labels_read':False,'optimizer_updates':0,
            'original_contract_sha256':sha(BASE/'CONTRACT.json'),'diagnostic_source_sha256':sha(__file__),'timestamp':time.time()})
    except Exception:
        import traceback
        dump(OUT/(a.mode+'_FAILED.json'),{'traceback':traceback.format_exc()});raise
if __name__=='__main__':main()
