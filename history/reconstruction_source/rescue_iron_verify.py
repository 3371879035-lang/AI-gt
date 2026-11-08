"""Independent label-only replays of selected per-response math conventions."""
import runtime
from runtime import X,Y,XT,TEST,load_base
from rescue_iron_mixed import MixedKernelCurvature,OUT
from pathlib import Path
from decimal import Decimal
from copy import deepcopy
import json,joblib,numpy as np,pandas as pd,csv,time

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.reader(f))[1:]

def main():
    started=time.perf_counter();base=load_base()
    model=joblib.load(Path('D:/AI钢铁/C17_rebuild/identified_seed170104_20261102/argument_centered_refit/model.joblib'))
    p8=base.base.base.r12.base.base.predict(X)
    choices=[('max_equal',['numpy','correct','correct','math','numpy']),('minimum_mean',['numpy','correct','numpy','math','numpy'])]
    records=[]
    for name,choice in choices:
        dest=OUT/f'verified_{name}';dest.mkdir()
        variants=[]
        for run in range(2):
            curve=MixedKernelCurvature(choice).fit(X,Y,runtime.CTX,base.base.iron,p8,base.base.time)
            candidate=deepcopy(model);candidate.curvature=curve
            p=candidate.predict(XT)
            path=dest/f'result_{run}.csv'
            pd.DataFrame(dict(sample_id=TEST.sample_id.to_numpy(),pred_tap_iron=p[:,0],pred_tap_time_len=p[:,1])).to_csv(path,index=False,float_format='%.10f',lineterminator='\n')
            if run==0:
                candidate.reconstruction_provenance='Curvature refitted from original labels with per-response math kernels chosen by offline historical-output comparison. Fixed original R16 and preserved label-trained group/cubic modules; original source not recovered.'
                joblib.dump(candidate,dest/'model.joblib',compress=3)
                joblib.dump(curve,dest/'curvature.joblib',compress=3)
            variants.append(path)
        loaded=joblib.load(dest/'model.joblib');p=loaded.predict(XT)
        pd.DataFrame(dict(sample_id=TEST.sample_id.to_numpy(),pred_tap_iron=p[:,0],pred_tap_time_len=p[:,1])).to_csv(dest/'reloaded.csv',index=False,float_format='%.10f',lineterminator='\n')
        assert variants[0].read_bytes()==variants[1].read_bytes()==(dest/'reloaded.csv').read_bytes()
        (dest/'result.csv').write_bytes(variants[0].read_bytes())
        records.append(dict(name=name,modes=choice,directory=str(dest),independent_curvature_retrain_identical=True,reload_identical=True))
    # Reference is read after all fits and reload predictions.
    gold=read(runtime.ROOT/'reference_c17.csv')
    for record in records:
        d=Path(record['directory']);actual=read(d/'result.csv')
        errors=[[abs(Decimal(a[j])-Decimal(b[j])) for a,b in zip(actual,gold)] for j in [1,2]]
        record.update(mean_difference_csv_units=[str(sum(e)/548) for e in errors],maximum_difference_csv_units=[str(max(e)) for e in errors],
            exact=[sum(v==0 for v in e) for e in errors],both_exact=sum(a==b==0 for a,b in zip(*errors)),
            original_csv_read_during_fit=False,recovered_direction_vectors_used=False,
            fitted_modules_this_verification=['curvature'],preserved_modules=['original R16','label-trained grouped lattice','label-trained cubic'])
        (d/'verification.json').write_text(json.dumps(record,indent=2),'utf-8')
    report=dict(seconds=time.perf_counter()-started,candidates=records)
    (OUT/'verification.json').write_text(json.dumps(report,indent=2),'utf-8')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
