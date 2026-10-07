"""DIAGNOSTIC ONLY: conditional on organizer confirming clock is interval END.
Not eligible for submission under the current conservative availability assumption.
"""
import json,time
import numpy as np
from run_experiments import HERE,DATA,metrics,fit_model,predict_model,feature_selection,CONFIGS
import features


def main():
    original=features.process_features
    def interval_end(*args,**kwargs):
        kwargs['delay_hours']=0
        return original(*args,**kwargs)
    features.process_features=interval_end
    try:X,y,t,end,meta=features.build_features(DATA)
    finally:features.process_features=original
    cols=feature_selection(meta['feature_names'],CONFIGS['cat_rate']);X=X[:,cols];names=[meta['feature_names'][i] for i in cols]
    out=HERE/'conditional_diagnostics';out.mkdir(exist_ok=True);t=t[:len(y)]
    for month in ['2024-09','2024-10','2024-11']:
        tick=time.time();start=float(np.datetime64(month+'-01','s').astype(np.int64));finish=float((np.datetime64(month,'M')+1).astype('datetime64[s]').astype(np.int64))
        tr=(t<start)&(end<=start);va=(t>=start)&(t<finish);config={**CONFIGS['cat_rate'],'compact':False}
        model=fit_model(X[:len(y)][tr],y[tr],t[tr],names,config);p=predict_model(model,X[:len(y)][va])
        row={'month':month,'eligibility':'DIAGNOSTIC_ONLY_REQUIRES_CONFIRMED_INTERVAL_END_TIMESTAMP','seconds':time.time()-tick,**metrics(y[va],p)}
        (out/f'clock_end_{month}.json').write_text(json.dumps(row,indent=2));print(json.dumps(row),flush=True)
if __name__=='__main__':main()
