"""Read-only combination of completed, identical-split parent bundles."""
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
import runner

ROOT=Path(__file__).resolve().parent
RECIPE={'Time':'cold retrained T2 Time recipe','Iron':'V16Reference IMQ/PSpline coupled Iron component',
        'fit_scope':'Same cached honest inner-OOF/A-B and outer train/evaluation partitions',
        'frozen_official_prediction_equality':False}
RECIPE_HASH=hashlib.sha256(json.dumps(RECIPE,sort_keys=True).encode()).hexdigest()


def build():
    t=runner.read(ROOT/'proposals/B008.json')['experiments'][0]
    iron=runner.read(ROOT/'proposals/B001.json')['experiments'][0]
    other={f['id']:f for f in iron['folds']};folds=[]
    for fold in t['folds']:
        tp=Path(fold['parent_path']);ip=Path(other[fold['id']]['parent_path'])
        tm=runner.read(tp.with_name('metadata.json'));im=runner.read(ip.with_name('metadata.json'))
        for k in ('dataset_sha256','protocol_sha256'):
            assert tm['contract'][k]==im['contract'][k]
        assert tm['prediction_sha256']==runner.sha(tp) and im['prediction_sha256']==runner.sha(ip)
        with np.load(tp,allow_pickle=False) as a,np.load(ip,allow_pickle=False) as b:
            assert set(a.files)==set(b.files)
            arrays={}
            for key in a.files:
                if key.endswith('_idx'):
                    assert np.array_equal(a[key],b[key]);arrays[key]=a[key].copy()
                else:
                    assert a[key].shape==b[key].shape and a[key].shape[1]==2
                    arrays[key]=a[key].copy();arrays[key][:,0]=b[key][:,0]
        contract=copy.deepcopy(tm['contract'])
        contract.update(kind='T2_Time_V16_Iron_composite',parent_recipe_hash=RECIPE_HASH,
                        reference_recipe=RECIPE,implementation_sha256=runner.sha(__file__),
                        source_parent_predictions={'Time':runner.sha(tp),'Iron':runner.sha(ip)},
                        source_parent_metadata={'Time':runner.sha(tp.with_name('metadata.json')),'Iron':runner.sha(ip.with_name('metadata.json'))})
        identity=hashlib.sha256(json.dumps(contract,sort_keys=True).encode()).hexdigest()
        path=ROOT/'data/parents/composite'/fold['id']/identity[:20]/'predictions.npz'
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():
            with np.load(path,allow_pickle=False) as old:
                assert all(np.array_equal(old[k],v) for k,v in arrays.items())
        else:np.savez_compressed(path,**arrays)
        meta={'identity':identity,'contract':contract,'parent_recipe_hash':RECIPE_HASH,
              'prediction_sha256':runner.sha(path),'recipe':RECIPE,
              'source_parents':{'Time':str(tp),'Iron':str(ip)},
              'selection_B_labels_enter_selection_A_parent':False,
              'selection_parent_recipe_matches_outer_parent':True}
        runner.save(path.with_name('metadata.json'),meta)
        folds.append({'id':fold['id'],'parent_path':str(path)})
    return {'parent_id':'T2_Time_V16_Iron_matched_composite_0930','parent_recipe_hash':RECIPE_HASH,
            'protocol_hash':t['protocol_hash'],'folds':folds,
            'claims_scope':'reused_history_same_T2_Time_V16_Iron_component_not_official_or_bitwise_frozen_T2'}
