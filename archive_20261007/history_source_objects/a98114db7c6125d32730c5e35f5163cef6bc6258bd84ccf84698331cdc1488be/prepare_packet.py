"""Only lawful FIT labels; recover raw features by ordered ID, never invert clipped x."""
from pathlib import Path
import os,sys,json,hashlib,pickle
os.environ['OMP_NUM_THREADS']='2';os.environ['MKL_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='2'
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'source'))
import numpy as np,pandas as pd,torch
from concept_geometry import GeometryConcepts,FEATURES
from concept_model import ConceptModel
torch.set_num_threads(2)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    workspace=ROOT.parents[2]
    source=workspace/'research/gpu_breakthrough_20261003/input_packets/repeat_f0_inner.pt'
    feature=workspace/'复赛_train/train_features(1).csv'
    assert sha(source)=='a812d4f54ea255c2b4ee0277df2dfcbe9c14782ffe7179e265482a98075d1f1b'
    assert sha(feature)=='9d8e243379b2be13da9884750d26c0825da9bb57df4aa1e57f3537d0ec9284c6'
    p=torch.load(source,map_location='cpu',weights_only=False)
    assert p['query_truth_physically_absent'] is True and p['scope']=='repeat_f0_inner'
    assert p['meta']['feature_names']==FEATURES[:21] and p['meta']['target_names']==['tap_iron','tap_time_len']
    fitids=list(map(str,p['fit_ids']));queryids=list(map(str,p['query_ids']))
    assert len(set(fitids))==1468 and len(set(queryids))==368 and not set(fitids)&set(queryids)
    d=pd.read_csv(feature).set_index('sample_id');assert d.index.is_unique
    def raw(ids,cat):return np.column_stack([d.loc[ids,FEATURES[:21]].to_numpy(float),cat.numpy()])
    x=raw(fitids,p['cat']);q=raw(queryids,p['query_cat']);y=p['physical_y'].numpy().astype(np.float64)
    # FIT labels are exact bytes from the already scope-verified capsule; no all-label table is opened.
    geom=GeometryConcepts().fit(x,y,fitids)
    fc=geom.transform(x);qc=geom.transform(q)
    model=ConceptModel(geom.statistics())
    checks={}
    for role,rawx,concepts,cat in [('FIT',x,fc,p['cat']),('query_features_only',q,qc,p['query_cat'])]:
        h,c=model.chart(torch.tensor(concepts),cat)
        with torch.no_grad():pred,g,theta,ratio=model.components(h,c)
        delta=float(np.max(np.abs(pred.numpy()-geom.native_predict(rawx))))
        clip=int(((ratio<=-6)|(ratio>=6)).sum());assert delta<1e-7 and clip==0
        checks[role]={'initial_native_max_abs':delta,'clip_count':clip,'rows':len(rawx)}
    out=ROOT/'private_packets';out.mkdir(exist_ok=True)
    assert not (out/'FIT.pt').exists(),'No overwrite of prepared packet'
    fit={'schema':'concept_FIT_v1','scope':p['scope'],'ids':fitids,'concepts':torch.tensor(fc),'category':p['cat'].clone(),
         'targets':torch.tensor(y),'statistics':{k:torch.as_tensor(v) for k,v in geom.statistics().items()}}
    query={'schema':'concept_query_features_v1','scope':p['scope'],'ids':queryids,'concepts':torch.tensor(qc),'category':p['query_cat'].clone()}
    torch.save(fit,out/'FIT.pt');torch.save(query,out/'QUERY_FEATURES.pt')
    (out/'geometry.pkl').write_bytes(pickle.dumps(geom))
    restored=pickle.loads((out/'geometry.pkl').read_bytes());assert np.array_equal(restored.transform(q),qc)
    receipt={'status':'actual_FIT_geometry_prepared_not_NN_training','scope':p['scope'],'FIT_rows':len(x),'query_rows':len(q),
      'source_capsule':str(source),'source_capsule_sha256':sha(source),'official_features':str(feature),'official_features_sha256':sha(feature),
      'source_feature_order':FEATURES,'target_order':['tap_iron','tap_time_len'],'design_widths':[sum(geom.imq_widths),sum(geom.time_widths)],
      'constant_concepts':int(geom.constant.sum()),'checks':checks,'query_truth_read':False,'full_parent_reproduced':False,
      'supervised_geometry_sameFIT_not_OOF':True,'development_inner_reused':True,'science_NN_updates':0,
      'source_sha256':{z.name:sha(z) for z in (ROOT/'source').glob('*.py')},
      'artifacts':{z.name:{'sha256':sha(z),'bytes':z.stat().st_size} for z in out.iterdir() if z.is_file()}}
    (ROOT/'ACTUAL_FIT_PREPARATION.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:receipt[k] for k in ['status','FIT_rows','query_rows','design_widths','constant_concepts','checks']}))
if __name__=='__main__':main()
