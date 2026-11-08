"""Refit the frozen research configuration on all supplied labeled rows."""
from common8 import *
from round8_model import Round8Regressor
if __name__=='__main__':
 (ROOT/'models').mkdir(exist_ok=True);(ROOT/'results').mkdir(exist_ok=True)
 with threadpool_limits(limits=1):
  m=Round8Regressor().fit(X,Y);joblib.dump(m,ROOT/'models/round8_model.joblib',compress=3);p=m.predict(T[FEATURES])
 pd.DataFrame(dict(sample_id=T.sample_id,pred_tap_iron=p[:,0],pred_tap_time_len=p[:,1])).to_csv(ROOT/'results/round8_research_predictions.csv',index=False,float_format='%.10f',encoding='utf-8')
