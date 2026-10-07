"""Actual full-FIT model initialization/update/save/load and exact geometry checks."""
import sys,importlib,pickle
import numpy as np
from evidence import ROOT,read,checked_load,write
from head_worker import MODULES
def main():
    jobs=read(ROOT/'HEAD_JOBS.json');d=checked_load(jobs[0]['data'],jobs[0]['data_sha256']);sys.path.insert(0,str(ROOT/'source/adapters'))
    import pair_model,sensitivity_context_model
    q=d['e0_query_x'][:73];mem=d['e0_memory_x'][:350];qj=d['e0_query_sensitivity'][:73];mj=d['e0_memory_sensitivity'][:350]
    before=pair_model.neighbors(q,mem,32);s_before=sensitivity_context_model.selection(q,mem,qj,mj,np.ones(22),'sensitivity')
    from bounded_geometry import configure
    configure();after=pair_model.neighbors(q,mem,32);s_after=sensitivity_context_model.selection(q,mem,qj,mj,np.ones(22),'sensitivity')
    assert all(np.array_equal(a,b) for a,b in zip(before,after)) and np.array_equal(s_before,s_after)
    z=checked_load(ROOT/'teachers/full_test/prediction.npz',read(ROOT/'teachers/full_test/RESULT.json')['prediction_sha256'])
    tq=checked_load(ROOT/'data/official_test_features.npz',read(ROOT/'SESSION.json')['test_feature_sha256']);results=[]
    for cid,(name,cls) in MODULES.items():
        job=next(j for j in jobs if j['candidate']==cid);module=importlib.import_module(name);m=getattr(module,cls)(job['graph'],d,job['seed']);module.optimize(m,1,None,job['seed']);m.mix=1.
        assert len(m.ids)==2754 and not set(m.ids)&set(tq['ids'])
        args=(tq['X'][:5],z['prediction'][:5,1],z['functions'][:5],tq['ids'][:5])
        if cid.startswith('04_'):args=args+(z['sensitivity'][:5],)
        a=m.predict(*args);b=pickle.loads(pickle.dumps(m)).predict(*args)
        assert np.array_equal(a,b) and np.isfinite(a).all() and (a>0).all()
        invalid=list(args);invalid[3]=m.ids[:5]
        try:m.predict(*invalid)
        except ValueError:pass
        else:raise AssertionError('Training IDs accepted as inference queries')
        results.append(dict(candidate=cid,actual_full_FIT_rows=2754,one_update_completed=True,save_load_predictions_byte_equal=True,training_ID_overlap_rejected=True))
        del m
    write(ROOT/'FULL_TRAINING_ENGINEERING_TESTS.json',dict(passed=True,bounded_geometry_indices_and_weights_byte_identical=True,query_sensitivity_geometry_byte_identical=True,actual_full_FIT_models=results,
        diagnostic_predictions_not_used_for_recipe_selection=True,test_labels_used=False))
    print('Actual full-data 5-class one-update tests passed; both bounded geometries byte-exact')
if __name__=='__main__':main()
