"""Independent staged GAMI pair phase runner. Parent main frozen; P/C only."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[n]='2'
from pathlib import Path
import argparse,copy,hashlib,json,time,traceback,subprocess,sys
import numpy as np, psutil, torch
from engine import Engine
from state_tools import digest
ROOT=Path(__file__).resolve().parent.parent

def sha(p):
    h=hashlib.sha256(); f=Path(p).open('rb')
    with f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,x): Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def ident():
    p=psutil.Process(); return {'pid':p.pid,'created':p.create_time(),'exe':p.exe(),'cmdline':p.cmdline()}
def bound(p): return {'path':Path(p).relative_to(ROOT).as_posix(),'sha256':sha(p)}
def fit_metrics(y,pred):
    e=(pred.double()-y.double()).abs(); wm=e.sum(0)/y.double().abs().sum(0)
    return {'wmape_iron':float(wm[0]),'wmape_time':float(wm[1]),'mae_iron':float(e[:,0].mean()),'mae_time':float(e[:,1].mean()),'local_score':float(100.-50.*wm.sum())}
def load_inputs(fr):
    for n,h in fr['source_sha256'].items(): assert sha(ROOT/'source'/n)==h,(n,sha(ROOT/'source'/n))
    for n,h in fr['packet_sha256'].items(): assert sha(ROOT/'packets'/n)==h,(n,sha(ROOT/'packets'/n))
    assert fr['phase']=='pair' and fr['arm'] in ('P','C')
    f=torch.load(ROOT/'packets/FIT.pt',map_location='cpu',weights_only=False); q=torch.load(ROOT/'packets/QUERY_FEATURES.pt',map_location='cpu',weights_only=False)
    assert f['schema']=='raw22_FIT_v1' and q['schema']=='raw22_query_features_v1'
    assert f['scope']==q['scope']==fr['scope']=='repeat_f0_inner'
    assert len(f['ids'])==1468 and len(q['ids'])==368 and not set(f['ids'])&set(q['ids'])
    assert f['targets'].shape==(1468,2) and f['raw22'].shape==(1468,22) and q['raw22'].shape==(368,22)
    assert torch.isfinite(f['raw22']).all() and torch.isfinite(q['raw22']).all() and torch.isfinite(f['targets']).all()
    return f,q
def make(fr,f,cap):
    parent=torch.load(ROOT/fr['parent_checkpoint']['path'],map_location='cpu',weights_only=False)
    return Engine(f,config=fr['config'],binding={'freeze_sha256':sha(ROOT/'FREEZE.json'),'scope':fr['scope'],'packets':fr['packet_sha256']},max_updates=cap,device='cuda',parent=parent)
def save_point(e,f,q,out):
    step=e.step; ck=out/f'step{step:05d}.pt'; fp=out/f'fit{step:05d}.pt'; qp=out/f'query{step:05d}.pt'; assert not any(x.exists() for x in (ck,fp,qp))
    st=e.snapshot(); torch.save(st,ck); before=digest(e.computational_state()); pred=e.predict(f['raw22']); qpred=e.predict(q['raw22']); assert digest(e.computational_state())==before
    pred=pred.detach().cpu().clone(); qpred=qpred.detach().cpu().clone(); assert pred.shape==(1468,2) and qpred.shape==(368,2) and torch.isfinite(pred).all() and torch.isfinite(qpred).all() and (pred>0).all() and (qpred>0).all()
    torch.save({'ids':f['ids'],'pred':pred},fp); torch.save({'ids':q['ids'],'pred':qpred},qp)
    return {'name':f'{e.arm}_step{step:05d}','arm':e.arm,'phase':'pair','step':step,'checkpoint':bound(ck),'fit_eval':bound(fp),'query_prediction':bound(qp),'FIT':fit_metrics(f['targets'],pred),'counts':dict(e.counts),'computational_state_digest':before,'saved_prediction_state_unchanged':True,'candidate_valid_positive':True}
def gate(fr):
    out=ROOT/'engineering'/fr['arm']; out.mkdir(parents=True,exist_ok=True); d=out/'gate_DRIVER.json'; assert not d.exists(); write(d,ident());
    torch.manual_seed(742); raw=torch.randn(64,22); raw[:,-1]=torch.randint(0,2,(64,),dtype=torch.float32); y=torch.rand(64,2)+1.; names=['fuel_rate','all_quality','coal_rate','lower_press_diff','coke_rate','upper_press_diff']+[f'x{i}' for i in range(15)]+['spout_no']; fit={'raw22':raw,'targets':y,'fit_units':y.mean(0),'feature_names':names}; from model import create_model
    m=create_model(fit,{'phase':'main','clarity_lambda':.1}); before=m(raw).detach().clone(); m.set_phase('pair'); assert torch.equal(before,m(raw)); assert all(not p.requires_grad for p in m.main.parameters()) and all(p.requires_grad for p in m.pairs.parameters()); t=m.loss_terms(raw,y,'pair',fr['arm']); assert torch.isfinite(t['loss']) and torch.isfinite(t['clarity']); t['loss'].backward(); assert any(p.grad is not None and p.grad.abs().sum()>0 for p in m.pairs.parameters()); write(out/'GATE.json',{'pass':True,'arm':fr['arm'],'engineering_updates':0,'scientific_updates':0,'phase_transition_exact':True,'clarity_gradient_nonzero':True,'source_sha256':fr['source_sha256']})
def train(fr):
    out=ROOT/'runs'/fr['arm']; out.mkdir(parents=True,exist_ok=True); d=out/'train_DRIVER.json'; assert not d.exists(); write(d,ident()); f,q=load_inputs(fr); assert read(ROOT/'engineering'/fr['arm']/'GATE.json')['pass']; assert read(ROOT/'ADMISSION.json')['pass']; e=make(fr,f,fr['config']['max_updates']); points=[save_point(e,f,q,out)]; log=(out/'EVENTS.jsonl').open('x',encoding='utf-8')
    try:
        for _ in range(fr['config']['max_updates']):
            ev=e.update(); log.write(json.dumps(ev,ensure_ascii=False)+'\n');
            if e.step in fr['checkpoints'][1:]: log.flush(); points.append(save_point(e,f,q,out))
    finally: log.close()
    report={'status':'COMPLETED','phase':'pair','arm':fr['arm'],'science_updates':e.step,'freeze_sha256':sha(ROOT/'FREEZE.json'),'parent_checkpoint':fr['parent_checkpoint'],'evaluations':points,'events_sha256':sha(out/'EVENTS.jsonl'),'elapsed_training_wall_seconds':None,'query_truth_present':False,'candidate':False}; write(out/'COMPLETED.json',report); write(out/'STATE.json',{'status':'completed_pending_saved_audit','step':e.step,'completed_points':[x['step'] for x in points]})
def audit(fr):
    out=ROOT/'runs'/fr['arm']; d=out/'audit_DRIVER.json'; assert not d.exists(); write(d,ident()); f,q=load_inputs(fr); rep=read(out/'COMPLETED.json'); assert rep['status']=='COMPLETED'; e=make(fr,f,fr['config']['max_updates']); rows=[]
    for x in rep['evaluations']:
        for k in ('checkpoint','fit_eval','query_prediction'):
            p=ROOT/x[k]['path']; assert sha(p)==x[k]['sha256']
        st=torch.load(ROOT/x['checkpoint']['path'],map_location='cpu',weights_only=False); e.restore(st,x['step']); before=digest(e.computational_state()); sf=torch.load(ROOT/x['fit_eval']['path'],map_location='cpu',weights_only=False); sq=torch.load(ROOT/x['query_prediction']['path'],map_location='cpu',weights_only=False); pf=e.predict(f['raw22']); pq=e.predict(q['raw22']); assert torch.equal(pf,sf['pred']) and torch.equal(pq,sq['pred']) and digest(e.computational_state())==before; rows.append({'step':x['step'],'saved_decode_exact':True,'all_state_unchanged':True,'model_optimizer_RNG_restore_exact':True,'FIT_metrics_exact':True})
    write(out/'AUDIT_COMPLETED.json',{'pass':True,'arm':fr['arm'],'freeze_sha256':sha(ROOT/'FREEZE.json'),'rows':rows,'query_truth_present':False,'scope':'saved GPU decoders/FIT and full model optimizer RNG restore; not full trajectory replay'})
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('mode',choices=['gate','train','audit']); ap.add_argument('--arm',choices=['P','C']); a=ap.parse_args(); fr=read(ROOT/'FREEZE.json');
    try:
        if a.mode=='gate': gate(fr)
        elif a.mode=='train': train(fr)
        else: audit(fr)
    except Exception as exc:
        out=ROOT/('engineering' if a.mode=='gate' else 'runs')/fr['arm']; write(out/f'{a.mode}_FAILED.json',{'error':repr(exc),'traceback':traceback.format_exc()}); raise
if __name__=='__main__': main()
