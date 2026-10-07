from __future__ import annotations
import argparse,hashlib,json,os,sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve();sys.path.insert(0,str(HERE));from attention_core import train_candidate
from controller import Controller
STATUS='single_selection_oof_transformer_v21';REQ={'schema','X_fit','y_fit','parent_fit_oof','fold_train_0','fold_hold_0','fold_train_1','fold_hold_1','fold_train_2','fold_hold_2'};OPT={'X_query','parent_query'}
def wmape(p,y): return np.abs(np.asarray(p)-np.asarray(y)).sum(0)/np.maximum(np.abs(np.asarray(y)).sum(0),1e-12)
def load(path):
 p=Path(path);z=np.load(p,allow_pickle=False);f=set(z.files)
 if not REQ.issubset(f) or f-REQ-OPT:raise ValueError({'unexpected':sorted(f-REQ-OPT)})
 if str(z['schema'].reshape(-1)[0]) not in {'strict_projection_v18','strict_projection_capsule_v18'}:raise ValueError('schema')
 X=np.asarray(z['X_fit'],np.float32);y=np.asarray(z['y_fit'],np.float32);par=np.asarray(z['parent_fit_oof'],np.float32)
 if X.ndim!=2 or X.shape[1]!=22 or y.shape!=(len(X),2) or par.shape!=y.shape:raise ValueError('shape')
 folds=[]
 for i in range(3):
  tr=np.asarray(z[f'fold_train_{i}'],np.int64);ho=np.asarray(z[f'fold_hold_{i}'],np.int64)
  if set(tr.tolist())&set(ho.tolist()):raise ValueError('fold overlap')
  folds.append((tr,ho))
 return {'X':X,'y':y,'par':par,'folds':folds,'sha':hashlib.sha256(p.read_bytes()).hexdigest()}
def job(arg):
 a,X,y,par,tr,ho,seed,od=arg;os.environ['OMP_NUM_THREADS']='2';os.environ['MKL_NUM_THREADS']='2'
 try:
  r=train_candidate(a['spec'],X[tr],y[tr],par[tr],X[ho],par[ho],seed,od);g=wmape(par[ho],y[ho])-wmape(r['pred'],y[ho]);return {**a,'observed':True,'fold':int(seed),'gain':g.tolist(),'utility':float(g.mean()),'selected_features':r['selected_features'],'restore':r['restore'],'device':r['device']}
 except Exception as e:return {**a,'observed':False,'fold':int(seed),'gain':None,'utility':None,'failed':repr(e)}
def run(cap,out,workers=1,segments=2,candidates=2):
 d=load(cap);root=Path(out);root.mkdir(parents=True,exist_ok=True);cp=root/'controller_state.json';ctrl=Controller.load(cp) if cp.exists() else Controller();allrows=[]
 with ProcessPoolExecutor(max_workers=workers,mp_context=get_context('spawn')) as pool:
  for seg in range(ctrl.s.get('step',0),segments):
   acts=ctrl.propose(seg,candidates);fs=[]
   for ai,a in enumerate(acts):
    for fi,(tr,ho) in enumerate(d['folds']):fs.append(pool.submit(job,(a,d['X'],d['y'],d['par'],tr,ho,20261005+seg*100+ai*10+fi,str(root/f'segment_{seg:03d}'/a['action_id'][:12]/f'fold_{fi:02d}'))))
   rows=[x.result() for x in fs];allrows.extend(rows)
   # All returned rewards, including failures, drive only the next proposal.
   grouped=[]
   for a in acts:
    ar=[r for r in rows if r['action_id']==a['action_id']];good=[r for r in ar if r.get('observed') and r.get('gain') is not None];g=np.mean([r['gain'] for r in good],0).tolist() if good else None;grouped.append({**a,'observed':bool(good),'gain':g,'fold_observations':ar})
   ctrl.observe(grouped,seg);ctrl.save(cp);(root/f'segment_{seg:03d}.json').write_text(json.dumps({'status':STATUS,'actions':acts,'all_observations':rows,'query_targets_loaded':False,'outer_targets_loaded':False},indent=2),encoding='utf-8')
 res={'status':STATUS,'science_status':'RESEARCH_ONLY_NO_OUTER_SCORE','capsule_sha256':d['sha'],'query_targets_loaded':False,'outer_targets_loaded':False,'controller_state':ctrl.h(),'observations':len(ctrl.s['obs'])};Path(out,'RESULT.json').write_text(json.dumps(res,indent=2,ensure_ascii=False),encoding='utf-8');return res
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--cap');ap.add_argument('--out');ap.add_argument('--workers',type=int,default=1);ap.add_argument('--segments',type=int,default=2);ap.add_argument('--candidates',type=int,default=2);ap.add_argument('--audit',action='store_true');a=ap.parse_args();d=load(a.cap)
 if a.audit:print(json.dumps({'status':STATUS,'capsule_sha256':d['sha'],'X_fit_shape':list(d['X'].shape),'fold_sizes':[[len(t),len(h)]for t,h in d['folds']],'query_targets_loaded':False,'outer_targets_loaded':False}));return
 print(json.dumps(run(a.cap,a.out,a.workers,a.segments,a.candidates),ensure_ascii=False))
if __name__=='__main__':main()
