"""Bounded own-task GPU worker/audit. No query labels, scheduling search or network access."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ['OMP_NUM_THREADS']='2';os.environ['MKL_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='2'
from pathlib import Path
import argparse,hashlib,json,sys,time,subprocess
import numpy as np,torch,psutil
from concept_engine import ConceptEngine,validate_optimizer
from state_tools import digest,cpu_tree
torch.set_num_threads(2);torch.set_num_interop_threads(2)
ROOT=Path(__file__).resolve().parent.parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,obj):Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
def identity():
    p=psutil.Process();return {'pid':p.pid,'created':p.create_time(),'exe':p.exe(),'cmdline':p.cmdline()}
def load(contract):
    for name,h in contract['source_sha256'].items():assert sha(ROOT/'source'/name)==h,('source',name)
    for name,h in contract['packet_sha256'].items():assert sha(ROOT/'packets'/name)==h,('packet',name)
    f=torch.load(ROOT/'packets/FIT.pt',weights_only=False,map_location='cpu')
    q=torch.load(ROOT/'packets/QUERY_FEATURES.pt',weights_only=False,map_location='cpu')
    assert set(f)=={'schema','scope','ids','concepts','category','targets','statistics'}
    assert set(q)=={'schema','scope','ids','concepts','category'}
    assert f['schema']=='concept_FIT_v1' and q['schema']=='concept_query_features_v1'
    assert f['scope']==q['scope']==contract['scope'] and not set(f['ids'])&set(q['ids'])
    assert len(f['ids'])==1468 and len(q['ids'])==368
    return f,q
def engine(f,arm,contract,cap=500):
    return ConceptEngine(f['statistics'],f['concepts'],f['category'],f['targets'],f['ids'],
        arm=arm,seed=741,scope_binding={'contract_sha256':sha(ROOT/'CONTRACT.json'),
        'packets':contract['packet_sha256']},max_updates=cap,device='cuda')
def wmape(y,p):return ((p-y).abs().sum(0)/y.abs().sum(0)).tolist()
def save_point(e,f,q,out):
    s=e.snapshot();torch.save(s,out/f'step{e.step:05d}.pt')
    before=digest(e.computational_state())
    pred=e.predict(q['concepts'],q['category']);fp=e.predict(f['concepts'],f['category'])
    assert digest(e.computational_state())==before
    torch.save({'query_ids':q['ids'],'query_prediction':pred,'FIT_prediction':fp},out/f'pred{e.step:05d}.pt')
    return {'step':e.step,'FIT_wmape':wmape(f['targets'],fp),'model_digest':digest(s['computational_state']['model']),
            'state_sha256':sha(out/f'step{e.step:05d}.pt'),'prediction_sha256':sha(out/f'pred{e.step:05d}.pt')}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['gate','gate_resume','train','audit']);ap.add_argument('--arm',choices=['P','C','J'],required=True);a=ap.parse_args()
    contract=json.loads((ROOT/'CONTRACT.json').read_text());f,q=load(contract)
    out=ROOT/('engineering' if a.mode.startswith('gate') else 'runs')/a.arm;out.mkdir(parents=True,exist_ok=True)
    ident=out/(a.mode+'_DRIVER.json');assert not ident.exists(),'Finite action cannot relaunch'
    write(ident,identity());start=time.time()
    try:
        if a.mode in ('gate','gate_resume'):
            e=engine(f,a.arm,contract,3)
            if a.mode=='gate_resume':
                e.restore(torch.load(out/'step2.pt',weights_only=False,map_location='cpu'),2);event=e.update()
                write(out/'RESUMED.json',{'state':digest(e.computational_state()),'event':event});return
            base=e.snapshot();points=[save_point(e,f,q,out)]
            events=[e.update(),e.update()];torch.save(e.snapshot(),out/'step2.pt');events.append(e.update())
            terminal=digest(e.computational_state())
            r=subprocess.run([sys.executable,'-X','utf8','-B',str(Path(__file__).resolve()),'gate_resume','--arm',a.arm],capture_output=True,text=True)
            assert r.returncode==0,r.stderr
            restored=json.loads((out/'RESUMED.json').read_text());assert restored=={'state':terminal,'event':events[-1]}
            pred=e.predict(q['concepts'],q['category']);chunk=e.predict(q['concepts'],q['category'],37)
            assert torch.allclose(pred,chunk,rtol=1e-7,atol=1e-5)
            write(out/'GATE.json',{'pass':True,'arm':a.arm,'initial_model_digest':digest(base['computational_state']['model']),
                'events':events,'GPU_name':torch.cuda.get_device_name(),'runtime':e.runtime,'freshprocess_restore_exact':True,
                'query_group_decode_close':True,'first_point':points[0],'seconds':time.time()-start,'engineering_updates':4,'science_updates':0})
        elif a.mode=='train':
            for arm in ('P','C','J'):assert json.loads((ROOT/'engineering'/arm/'GATE.json').read_text())['pass']
            assert json.loads((ROOT/'ADMISSION.json').read_text())['contract_sha256']==sha(ROOT/'CONTRACT.json')
            e=engine(f,a.arm,contract);points=[save_point(e,f,q,out)]
            with (out/'EVENTS.jsonl').open('w',encoding='utf-8') as log:
                while e.step<500:
                    event=e.update();log.write(json.dumps(event)+'\n')
                    if e.step%100==0:
                        log.flush();write(out/'STATE.json',{'step':e.step,'last_event':event,'seconds':time.time()-start})
            points.append(save_point(e,f,q,out))
            write(out/'COMPLETED.json',{'arm':a.arm,'science_updates':e.step,'points':points,'seconds':time.time()-start,
                'source_contract_sha256':sha(ROOT/'CONTRACT.json'),'events_sha256':sha(out/'EVENTS.jsonl'),
                'max_allocated_GPU_bytes':torch.cuda.max_memory_allocated(),'query_truth_present':False})
        else:
            report=json.loads((out/'COMPLETED.json').read_text());e=engine(f,a.arm,contract);checks=[]
            for point in report['points']:
                step=point['step'];assert sha(out/f'step{step:05d}.pt')==point['state_sha256']
                assert sha(out/f'pred{step:05d}.pt')==point['prediction_sha256']
                s=torch.load(out/f'step{step:05d}.pt',weights_only=False,map_location='cpu');e.restore(s,step)
                p=torch.load(out/f'pred{step:05d}.pt',weights_only=False,map_location='cpu')
                assert p['query_ids']==q['ids']
                qp=e.predict(q['concepts'],q['category']);fp=e.predict(f['concepts'],f['category'])
                assert torch.equal(qp,p['query_prediction']) and torch.equal(fp,p['FIT_prediction'])
                assert wmape(f['targets'],fp)==point['FIT_wmape']
                checks.append({'step':step,'saved_gpu_decoder_exact':True,'all_state_restore_exact':True})
            events=[json.loads(x) for x in (out/'EVENTS.jsonl').read_text().splitlines()]
            assert len(events)==500 and [x['step'] for x in events]==list(range(1,501))
            assert sha(out/'EVENTS.jsonl')==report['events_sha256']
            write(out/'AUDIT_COMPLETED.json',{'pass':True,'checks':checks,'scope':'all2 saved GPU decoder/FIT metric and full model optimizer RNG restoration, NOT full trajectory replay',
                'events_hash_exact':True,'seconds':time.time()-start,'scientific_retraining_updates':0})
    except Exception as ex:
        import traceback
        write(out/(a.mode+'_FAILED.json'),{'error':repr(ex),'traceback':traceback.format_exc()});raise
if __name__=='__main__':main()
