"""Freshly refit all 24 outer folds for the frozen round-eight configuration."""
from common8 import *
from round8_model import Round8Regressor
import hashlib

def one(n,seed,k,tr,va):
 with threadpool_limits(limits=1):
  t=time.time();m=Round8Regressor().fit(X.iloc[tr],Y[tr]);p=m.predict(X.iloc[va]);b=m.base.predict(X.iloc[va])
  emit(dict(n=n,seed=seed,fold=k,seconds=time.time()-t,base_max_difference=float(abs(b-OLD[f'{n}fold_{seed}_round7'][va]).max())))
  return n,seed,k,va,b,p

def main():
 t=time.time();config=json.loads((ROOT/'round8_config.json').read_text());(ROOT/'models').mkdir(exist_ok=True);(ROOT/'results').mkdir(exist_ok=True)
 out=Parallel(n_jobs=3)(delayed(one)(n,s,k,tr,va) for n in [5,3] for s in SEEDS for k,(tr,va) in enumerate(folds(s,n)))
 arrays=dict(actual=Y,sample_id=D.sample_id.to_numpy(dtype=str));md=0
 for n,s,k,va,b,p in out:
  for name,a in [('round7',b),('round8',p)]:
   key=f'{n}fold_{s}_{name}'
   if key not in arrays:arrays[key]=np.zeros_like(Y)
   arrays[key][va]=a
  key=f'{n}fold_{s}_fold_id'
  if key not in arrays:arrays[key]=np.zeros(len(Y),dtype=int)
  arrays[key][va]=k
  md=max(md,float(abs(b-OLD[f'{n}fold_{s}_round7'][va]).max()))
 groups={}
 for n in [5,3]:
  g={}
  for s in SEEDS:
   a={v:metrics(Y,arrays[f'{n}fold_{s}_{v}']) for v in ['round7','round8']};a['score_improvement']=a['round8']['score']-a['round7']['score'];g[str(s)]=a
  m={v:{key:float(np.mean([g[str(s)][v][key] for s in SEEDS])) for key in g[str(SEEDS[0])][v]} for v in ['round7','round8']};m['score_improvement']=m['round8']['score']-m['round7']['score'];g['mean']=m;groups[f'{n}fold']=g
 screen_diff=0.
 for s in SEEDS:
  delta=np.zeros_like(Y)
  for entry in config['corrections']:
   c=entry['model'];l='warp_'+'_'.join(str(c[k]) for k in ['target','warp','strength','center_reg','scale_prior','weight'])
   delta+=entry['step']*np.load(ROOT/'results'/f'{l}_5_{s}.npz')['delta']
  if 'geometry' in config:
   g=config['geometry'];gd=np.load(ROOT/'results/final_geometry_screen.npz')[str(s)]
   delta+=g['step']*gd
  pp=OLD[f'5fold_{s}_round7']*np.exp(delta);screen_diff=max(screen_diff,float(abs(pp-arrays[f'5fold_{s}_round8']).max()))
 report=dict(version=config['version'],configuration=config,score_definition='100 - 50*(sum(abs(iron_error))/sum(iron) + sum(abs(time_error))/sum(time))',rows=len(Y),seeds=SEEDS,metrics=groups,validation_scope='All six partitions are reused development partitions. Five-fold OOF labels selected candidate families and mixture steps. These scores are not a nested or independent assessment of model selection. The final geometry combination was frozen before its three-fold run; phase-1 three-fold results and previous rounds had already been inspected.',fit_scope='Each predictor fit uses only that fold\'s training features and labels. IDs/row order are excluded. No hidden test labels, no unlabeled test data in the final fit.',official_result_for_round8=None,platform_submissions_this_round=0,baseline_reproduction_max_abs_difference=md,screen_vs_fresh_pipeline_max_abs_difference=screen_diff,goal=96.5,five_fold_goal_gap=96.5-groups['5fold']['mean']['round8']['score'],three_fold_goal_gap=96.5-groups['3fold']['mean']['round8']['score'],status='target_met' if min(groups['5fold']['mean']['round8']['score'],groups['3fold']['mean']['round8']['score'])>=96.5 else 'target_not_met',elapsed_seconds=time.time()-t)
 emit(report,'round8_validation_metrics.json');np.savez_compressed(ROOT/'results/round8_final_oof.npz',**arrays)
 with threadpool_limits(limits=1):
  model=Round8Regressor().fit(X,Y);joblib.dump(model,ROOT/'models/round8_model.joblib',compress=3);pred=model.predict(T[FEATURES])
 result=pd.DataFrame(dict(sample_id=T.sample_id,pred_tap_iron=pred[:,0],pred_tap_time_len=pred[:,1]));file=ROOT/'results/round8_research_predictions.csv';result.to_csv(file,index=False,float_format='%.10f',encoding='utf-8')
 assert len(result)==548 and pred.shape==(548,2) and np.isfinite(pred).all() and (pred>=0).all() and result.sample_id.is_unique and set(result.sample_id)==set(T.sample_id)
 emit(dict(rows=len(result),columns=list(result),all_ids_match=True,predictions_finite_nonnegative=True,csv_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),intended_use='Research checkpoint, not a 96.5-qualified platform submission'),'round8_export_checks.json')
if __name__=='__main__':main()
