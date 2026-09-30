"""Extract each nested OOF expert bank from its own fitted parameter set."""
from pathlib import Path
import json,sys,hashlib
import numpy as np
import pandas as pd
import canonical_parent as cp

ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def build(fold):
    bundle=cp.get_parent_bundle(fold,build=False,data_dir=ROOT/'data')
    x,_,ids,names,protocol=cp.base.load_dataset(ROOT/'data')
    runtime=cp.load_file('_canonical_t2_runtime',ROOT/'canonical_source/runtime.py')
    _,_,dist=runtime.load_sources()
    keys={'selection_train_oof':'selection_train_bank','selection_valid':'selection_valid_bank',
          'outer_train_oof':'train_oof_bank','outer_valid':'valid_bank'}
    indices={'selection_train_bank':bundle['selection_train_idx'],'selection_valid_bank':bundle['selection_valid_idx'],
             'train_oof_bank':bundle['train_idx'],'valid_bank':bundle['valid_idx']}
    arrays={k:np.full((len(ix),9),np.nan) for k,ix in indices.items()}
    coverage={k:np.zeros(len(ix),int) for k,ix in indices.items()}
    maps={k:{int(v):i for i,v in enumerate(ix)} for k,ix in indices.items()}
    assert bundle['metadata']['fit_count']==8
    for t in bundle['metadata']['fit_trace']:
        fit,query=set(t['fit_idx']),np.array(t['eval_idx'],int)
        if fit & set(query):raise ValueError('Parent-bank fit/query overlap')
        if t['stage'].startswith('selection') and not fit<=set(bundle['selection_train_idx']):
            raise ValueError('Selection bank accessed B labels')
        models=ROOT/'data/canonical_fits'/t['detail']['identity'][:24]/'models'
        frame=pd.DataFrame(x[query],columns=names.tolist());frame.insert(0,'sample_id',ids[query])
        _,parts=runtime.predict_frame(frame,models=models,return_parts=True)
        upstream=runtime.expert_predict(models/'upstream_expert_260927.pt',frame,dist)
        bank=np.column_stack([parts['v20y'][:,1],parts['mdv2_time'],parts['expert_times'].T,upstream])
        k=keys[t['stage'].split('/')[0]];pos=[maps[k][int(v)] for v in query]
        arrays[k][pos]=bank;coverage[k][pos]+=1
    assert all((v==1).all() for v in coverage.values())
    assert all(np.isfinite(v).all() for v in arrays.values())
    directory=ROOT/'data/canonical_banks'/fold/bundle['metadata']['identity'][:20]
    directory.mkdir(parents=True,exist_ok=True);path=directory/'features.npz'
    np.savez_compressed(path,**arrays,**{k:bundle[k] for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')})
    parent_path=ROOT/'data/parents'/cp.KIND/fold/bundle['metadata']['identity'][:20]/'predictions.npz'
    meta={'fold':fold,'parent_prediction_sha256':sha(parent_path),'dataset_sha256':protocol['dataset_sha256'],
        'features_sha256':sha(path),'parent_recipe_hash':bundle['metadata']['parent_recipe_hash'],
        'bank_names':['V20Y_time','MDV2_time']+['expert_'+str(s) for s in runtime.SEEDS]+['upstream_260927'],
        'query_labels_used':False,'selection_A_and_B_independently_fitted':True,'fit_count':8}
    mpath=directory/'metadata.json';mpath.write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return {'id':fold,'parent_path':str(parent_path),'bank_path':str(path),'bank_hash':sha(path),
            'bank_metadata':str(mpath),'bank_metadata_hash':sha(mpath)}

if __name__=='__main__':
    print(json.dumps([build(f) for f in ('dev0','dev1','dev2')],ensure_ascii=False,indent=2))
