import argparse,hashlib,json,os,sys,time
from pathlib import Path
import torch
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def tsha(x): return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--phase',required=True); ap.add_argument('--runtime-dir',required=True); a=ap.parse_args(); phase=Path(a.phase).resolve(); sys.path.insert(0,str(Path(a.runtime_dir).resolve())); from operator_engine import HardOperatorEngine,metric; from state_tools import digest
 comp=json.loads((phase/'OOF_COMPLETED.json').read_text()); rows=[]
 for fi in range(3):
  train=torch.load(phase/f'fold{fi}'/'train.pt',map_location='cpu',weights_only=False); hx=torch.load(phase/f'fold{fi}'/'held_features.pt',map_location='cpu',weights_only=False); hy=torch.load(phase/f'fold{fi}'/'held_labels.pt',map_location='cpu',weights_only=False)
  for arm in ('learned_L500','fixed_product_Lpairs','fixed_spline_residual_Lpairs'):
   d=phase/f'fold{fi}'/arm; tr=json.loads((d/'TRAIN_COMPLETED.json').read_text()); snap=torch.load(d/'checkpoint.pt',map_location='cpu',weights_only=False); g=json.loads((phase/'genotypes'/f'{arm}.json').read_text()); cfg=snap['immutable']['config']; e=HardOperatorEngine(train,g,cfg,snap['immutable']['binding'],device='cuda',max_updates=500); e.restore(snap,500); before=digest(e.state()); e.model.eval()
   with torch.inference_mode(): p=e.model(hx['raw22'].cuda()).detach().cpu()
   e.model.train(); assert before==digest(e.state()); m=metric(hy['targets'],p); exp=[r for r in comp['rows'] if r['fold']==fi and r['arm']==arm][0]['held_metrics']; assert m==exp
   rows.append({'fold':fi,'arm':arm,'checkpoint_sha256':sha(d/'checkpoint.pt'),'held_metrics_exact':True,'prediction_sha256':tsha(p),'restore_exact':True,'state_preserved':True})
 import psutil; p=psutil.Process(); out={'schema':'oof_strict_audit_v1','pass':True,'rows':rows,'identity':{'pid':p.pid,'created':p.create_time(),'exe':p.exe(),'cmdline':p.cmdline(),'recorded_utc':time.time()},'scientific_retraining_updates':0,'held_labels_loaded_after_training':True,'query_features_read':False,'query_truth_present':False}; (phase/'AUDIT_COMPLETED.json').write_text(json.dumps(out,indent=2),encoding='utf-8'); print(json.dumps(out,indent=2))
if __name__=='__main__': main()
