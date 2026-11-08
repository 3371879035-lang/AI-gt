from common8 import *
from itertools import product
import shutil
b=np.stack([OLD[f'5fold_{s}_round7'] for s in SEEDS]);ap=np.stack([np.load(ROOT/'results/round8_final_oof.npz')[f'5fold_{s}_round8'] for s in SEEDS]);da=np.log(ap/b);yy=Y[None]
gp=[dict(np.load(ROOT/'results'/f'geometry_gaussian_16_8_5_{s}.npz')) for s in SEEDS]
rows=[]
for name in gp[0]:
 if not name.endswith('_w-1'):continue
 dg=np.log(np.stack([g[name] for g in gp])/b)
 for wa,wg in product([0,.5,1,1.5,2],[-1,0,.3,.5,.7,1,1.5,2,3]):
  p=b*np.exp(wa*da+wg*dg);scores=100-50*(abs(p-yy).sum(1)/Y.sum(0)).sum(1);rows.append(dict(name=name,shape_step=wa,geometry_step=wg,mean=float(scores.mean()),scores=scores.tolist()))
rows.sort(key=lambda a:-a['mean']);best=rows[0];emit({'evaluations':len(rows),'top':rows[:20]},'geometry_combination_selection.json')
# Freeze before fitting any new-geometry three-fold model.
for src,dst in [('round8_config.json','phase1_config.json'),('results/round8_validation_metrics.json','results/phase1_validation_metrics.json'),('results/round8_final_oof.npz','results/phase1_final_oof.npz'),('results/round8_research_predictions.csv','results/phase1_predictions.csv'),('models/round8_model.joblib','models/phase1_model.joblib')]:shutil.copy2(ROOT/src,ROOT/dst)
c=json.loads((ROOT/'round8_config.json').read_text());name=best['name'].split('_');c['version']='round8_geometry_research_20261031';c['geometry']=dict(mode='gaussian',neighbors=16,dim=8,kernel=name[0],length=float(name[1][1:]),alpha=float(name[2][1:]),step=-best['geometry_step'])
for e in c['corrections']:e['step']*=best['shape_step']
c['selection']+=' Phase 2: geometry family/length/penalty and combined steps selected on the same reused five-fold partitions. Phase-1 three-fold outcomes already inspected; the final result is development validation, not independent.'
c['fivefold_screening_scores']=best['scores'];c['fivefold_screening_mean']=best['mean'];(ROOT/'round8_config.json').write_text(json.dumps(c,ensure_ascii=False,indent=2));emit(c,'frozen_geometry_config.json')
