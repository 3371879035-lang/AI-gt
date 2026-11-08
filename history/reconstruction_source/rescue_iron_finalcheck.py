import runtime
from runtime import X,Y,XT,TEST,load_base
from rescue_iron_mixed import MixedKernelCurvature,OUT
from pathlib import Path
from copy import deepcopy
from decimal import Decimal
import json,joblib,pandas as pd,csv

def main():
    modes=['numpy','correct','numpy','math','numpy'];order=['separate','separate','left','left','symmetric']
    out=OUT/'verified_order_460';out.mkdir()
    base=load_base();p8=base.base.base.r12.base.base.predict(X)
    model=joblib.load(Path('D:/AI钢铁/C17_rebuild/identified_seed170104_20261102/argument_centered_refit/model.joblib'))
    for run in range(2):
        curve=MixedKernelCurvature(modes,order=order).fit(X,Y,runtime.CTX,base.base.iron,p8,base.base.time)
        m=deepcopy(model);m.curvature=curve;p=m.predict(XT)
        pd.DataFrame(dict(sample_id=TEST.sample_id.to_numpy(),pred_tap_iron=p[:,0],pred_tap_time_len=p[:,1])).to_csv(out/f'result_{run}.csv',index=False,float_format='%.10f',lineterminator='\n')
        if run==0:joblib.dump(m,out/'model.joblib',compress=3);joblib.dump(curve,out/'curvature.joblib',compress=3)
    assert (out/'result_0.csv').read_bytes()==(out/'result_1.csv').read_bytes()
    (out/'result.csv').write_bytes((out/'result_0.csv').read_bytes())
    p=joblib.load(out/'model.joblib').predict(XT)
    pd.DataFrame(dict(sample_id=TEST.sample_id.to_numpy(),pred_tap_iron=p[:,0],pred_tap_time_len=p[:,1])).to_csv(out/'reloaded.csv',index=False,float_format='%.10f',lineterminator='\n')
    assert (out/'result.csv').read_bytes()==(out/'reloaded.csv').read_bytes()
    with (runtime.ROOT/'reference_c17.csv').open(encoding='utf-8-sig',newline='') as f:gold=list(csv.reader(f))[1:]
    with (out/'result.csv').open(encoding='utf-8',newline='') as f:pred=list(csv.reader(f))[1:]
    e=[[abs(Decimal(a[j])-Decimal(b[j])) for a,b in zip(pred,gold)] for j in [1,2]]
    report=dict(directory=str(out),modes=modes,order=order,exact=[sum(v==0 for v in a) for a in e],
        mean_difference_csv_units=[str(sum(a)/548) for a in e],maximum_difference_csv_units=[str(max(a)) for a in e],both_exact=sum(a==b==0 for a,b in zip(*e)),
        independent_curvature_retrain_identical=True,reload_identical=True,original_csv_read_during_fit=False,recovered_direction_vectors_used=False,
        fitted_modules_this_verification=['curvature'],preserved_modules=['original R16','label-trained grouped lattice','label-trained cubic'])
    (out/'verification.json').write_text(json.dumps(report,indent=2),'utf-8')
    (out/'recipe.json').write_text(json.dumps(dict(module='rescue_iron_mixed',class_name='MixedKernelCurvature',kwargs=dict(modes=modes,argument='centered',order=order)),indent=2),'utf-8')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
