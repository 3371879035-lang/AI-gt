"""Check original R16 objects and the training signals encoded by later kernels."""
import runtime
from runtime import X,Y,XT,load_base
from pathlib import Path
import sys,types,json,joblib,numpy as np

root=Path('D:/AI钢铁/C17_rebuild/identified_seed170104_20261102/r16_target_provenance')
r17root=Path('C:/Users/huani/Desktop/round17_research_checkpoint')
r18root=Path('D:/AI钢铁/交付/R00_R18_逐版复现/R18/round18_verified_research')
sys.path.extend([str(r17root),str(r18root)])
for module,classname in [('model17','Round17Regressor'),('model18','Round18Regressor')]:
    stub=types.ModuleType(module);setattr(stub,classname,type(classname,(),{}));sys.modules[module]=stub
saved=load_base();pred=saved.predict(X);test=saved.predict(XT)
residual=np.log(Y/pred);centered=residual-residual.mean(0)
rows=[]
for name,path in [('alternate_R17',r17root/'outputs/model17.joblib'),('R18',r18root/'outputs/model18.joblib')]:
    m=joblib.load(path);p=m.base.predict(X);pt=m.base.predict(XT)
    kernel=m.anova.kernels(m.anova.Z)[m.anova.order-1]/m.anova.norms[m.anova.order-1]
    reconstructed_signal=kernel@m.anova.coef+m.anova.alpha*m.anova.coef
    expected=np.sign(residual)*np.std(residual,axis=0)*np.sqrt(np.pi/2)
    expected-=expected.mean(0)
    historical_sd=(reconstructed_signal.max(0)-reconstructed_signal.min(0))/(2*np.sqrt(np.pi/2))
    historical_energy=len(X)*historical_sd**2
    record=dict(source=name,training_prediction_max_difference=np.max(abs(p-pred),axis=0).tolist(),
        test_prediction_max_difference=np.max(abs(pt-test),axis=0).tolist(),
        stored_kernel_signal=m.anova.signal,
        reconstructed_training_signal_max_difference=np.max(abs(reconstructed_signal-expected),axis=0).tolist(),
        inferred_historical_centered_residual_energy=historical_energy.tolist(),
        current_centered_residual_energy=np.sum(centered**2,axis=0).tolist(),
        energy_difference=(historical_energy-np.sum(centered**2,axis=0)).tolist())
    rows.append(record)
    np.savez(root/f'{name}_comparison.npz',training_prediction=p,prediction=pt)
(root/'historical_signal_comparison.json').write_text(json.dumps(rows,indent=2),'utf-8')
print(json.dumps(rows,indent=2))
