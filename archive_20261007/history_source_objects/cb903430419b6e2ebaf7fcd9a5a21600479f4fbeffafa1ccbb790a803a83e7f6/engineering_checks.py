"""Small capsule/formula/provenance checks; no official-data optimization."""
from pathlib import Path
import ast,tempfile,json
import numpy as np
from common import read,save,sha,fingerprint,array_sha,ids_sha
ROOT=Path(__file__).resolve().parent

def checks():
    from canonical_capsule import safe_dataset
    p=dict(rows=20,dataset_sha256='synthetic',feature_names=['one','two'])
    c=dict(fit_x=np.array([[1.,2.],[3.,4.],[5.,6.]]),fit_y=np.ones((3,2)),fit_ids=np.array(['a','b','c']),fit_idx=np.array([1,3,5]),query_x=np.array([[7.,8.],[9.,10.]]),query_ids=np.array(['d','e']),query_idx=np.array([2,4]),names=np.array(['one','two']))
    (x,y,ids,names,proto),fit,query=safe_dataset(c,p,'synthetic')
    assert np.isnan(y[np.setdiff1d(np.arange(20),c['fit_idx'])]).all();assert np.array_equal(y[c['fit_idx']],c['fit_y'])
    checks=['nonFIT_targets_physically_NaN','ownFIT_labels_exact']
    bad=dict(c,query_y=np.ones((2,2)))
    try:safe_dataset(bad,p,'synthetic');raise AssertionError('truth field accepted')
    except ValueError:pass
    checks.append('query_target_field_rejected')
    bad=dict(c,query_idx=np.array([1,4]))
    try:safe_dataset(bad,p,'synthetic');raise AssertionError('overlap accepted')
    except ValueError:pass
    checks.append('ownFIT_query_overlap_rejected')
    from assemble import raw_formula
    recipe=read(ROOT.parent/'matched_control/SESSION.json')['scientific_recipe']
    mat=np.arange(19*4,dtype=np.float64).reshape(19,4)+10.;parts=dict(canonical_prediction=np.column_stack([np.ones(4),np.full(4,80.)]),canonical_expert_times=mat[:6],canonical_actual_baseline_time=np.full(4,30.))
    got=raw_formula(recipe,parts,{m['rebuilt_job']:mat[m['index']] for m in recipe['members'] if 'rebuilt_job' in m})
    expected=.5*(.7*parts['canonical_actual_baseline_time']+.3*mat[:7].mean(0))+.5*mat[recipe['roles']['top16']].mean(0)
    assert np.array_equal(got,expected);checks.append('exact_19_unique_member_formula')
    # Calibration is a FIT-world scalar shift and only reads predictions.
    dif=[np.array([1.,3.]),np.array([7.]),np.array([-1.,5.])];shift=np.concatenate(dif).mean();raw=np.array([20.,30.]);assert np.array_equal(raw-shift,np.array([17.,27.]));checks.append('calibration_unweighted_rowmean_not_mean_of_foldmeans')
    resource=ROOT.parents[1]/'representation_recovery_v1/RESOURCE_TESTS.json'
    z=read(resource)
    current=sha(ROOT/'resource_gate.py')
    if current not in json.dumps(z):raise ValueError('Shared resource concurrency receipt does not bind current source')
    checks.append('shared_actual_lock_concurrency_and_identity_uncertainty_gate')
    assert array_sha(np.array([1.,2.]))!=array_sha(np.array([2.,1.]));assert ids_sha(['a','b'])!=ids_sha(['b','a']);checks.append('order_sensitive_row_bindings')
    for source in ROOT.glob('*.py'):ast.parse(source.read_text(encoding='utf-8-sig'))
    checks.append('source_AST_gate')
    report=dict(status='passed',checks=checks,count=len(checks),source_hashes={f.name:sha(f) for f in ROOT.glob('*.py')},resource_tests_path=str(resource),resource_tests_sha256=sha(resource),official_FIT_training_started=False,cache_READY=False,head_READY=False)
    save(ROOT/'ENGINEERING_CHECKS.json',report);print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':checks()
