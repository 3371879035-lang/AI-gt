"""Generated-only contracts. Never opens dataset/cache/checkpoint files."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import ctypes
import copy
import hashlib
import json
from pathlib import Path
import time
from source import Block, World, diagnose


def available_gib():
    class S(ctypes.Structure):
        _fields_ = [('length',ctypes.c_ulong),('load',ctypes.c_ulong)] + [(n,ctypes.c_ulonglong) for n in ('total','avail','page','availpage','virt','availvirt','extended')]
    s = S(); s.length = ctypes.sizeof(s)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
        raise OSError('RAM query failed')
    return s.avail / 2**30


def fixture():
    a,b,tr = tuple(range(6)),tuple(range(6,9)),tuple(range(9))
    y = {i:50.+i for i in tr}; h='a'*64
    def blocks(parts, universe, offset):
        return tuple(Block(tuple(q),tuple(i for i in universe if i not in q),
                           tuple(y[i]+offset for i in q),tuple(i for i in universe if i not in q)) for q in parts)
    return dict(a_ids=a,b_ids=b,tr_ids=tr,y_a={i:y[i] for i in a},y_b={i:y[i] for i in b},y_tr=y,
                selection_train_oof=World('selection_train_oof',h,blocks(((0,1),(2,3),(4,5)),a,2.)),
                selection_valid_full_a=World('selection_valid_full_a',h,(Block(b,a,tuple(y[i]-1 for i in b),a),)),
                train_oof=World('train_oof',h,blocks(((0,3,6),(1,4,7),(2,5,8)),tr,-2.)),
                feature_groups={i:'even' if i%2==0 else 'odd' for i in tr},
                grouping_declaration='Generated row parity only; actual grouping must be predefined X-only nominal feature')


def main():
    start=time.monotonic(); admitted=available_gib()
    if admitted < 5.9:raise MemoryError('Generated contract deferred: preimport reserve5.9GiB')
    checks=[]
    def check(name, fn):
        assert fn(),name
        checks.append(name)
    def rejects(name, mutate):
        f=fixture();mutate(f)
        try:diagnose(**f)
        except (ValueError,TypeError):checks.append(name);return
        raise AssertionError(name)
    f=fixture(); before=copy.deepcopy(f); r=diagnose(**f)
    check('caller_inputs_unchanged',lambda:f==before)
    check('A_same_row_bridge_exact',lambda:r['paired_world_bridges']['A']['all_rows']['residual_right_minus_left']['mean']==4.)
    check('B_same_row_bridge_exact',lambda:r['paired_world_bridges']['B']['all_rows']['residual_right_minus_left']['mean']==1.)
    check('opposite_sign_residuals_detected',lambda:r['paired_world_bridges']['A']['all_rows']['residual_sign_flip_fraction']==1.)
    check('composition_identity',lambda:r['cross_population_residual_gap']['decomposition']['arithmetic_identity_error']<1e-12)
    check('no_training_or_significance_outputs',lambda:r['new_fits']==0 and 'p_value' not in json.dumps(r))
    shifted=fixture()
    for k in ('y_a','y_b','y_tr'):shifted[k]={i:v+7 for i,v in shifted[k].items()}
    s=diagnose(**shifted)
    check('label_translation_cancels_bridge',lambda:s['paired_world_bridges']['A']['all_rows']['residual_right_minus_left']==r['paired_world_bridges']['A']['all_rows']['residual_right_minus_left'])
    rev=fixture()
    for k in ('a_ids','b_ids','tr_ids'):rev[k]=tuple(reversed(rev[k]))
    t=diagnose(**rev)
    check('identity_alignment_not_positional',lambda:t==r)
    rejects('extra_outer_target_rejected',lambda q:q['y_tr'].update({999:42.}))
    rejects('overlap_rejected',lambda q:q.update(b_ids=(0,7,8)))
    rejects('different_same_row_label_rejected',lambda q:q['y_b'].update({6:57.}))
    rejects('missing_group_rejected',lambda q:q['feature_groups'].pop(8))
    rejects('nonfinite_label_rejected',lambda q:q['y_a'].update({0:float('nan')}))
    rejects('recipe_drift_rejected',lambda q:q.update(train_oof=World('train_oof','b'*64,q['train_oof'].blocks)))
    q=fixture();w=q['selection_valid_full_a'];z=w.blocks[0]
    rejects('query_in_parent_fit_rejected',lambda f:f.update(selection_valid_full_a=World(w.name,w.recipe_hash,(Block(z.query_ids,z.fit_ids+(6,),z.time_predictions,z.calibration_fit_ids+(6,)),))))
    rejects('calibration_scope_mismatch_rejected',lambda f:f.update(selection_valid_full_a=World(w.name,w.recipe_hash,(Block(z.query_ids,z.fit_ids,z.time_predictions,z.fit_ids[:-1]),))))
    rejects('duplicate_query_rejected',lambda f:f.update(selection_valid_full_a=World(w.name,w.recipe_hash,(Block((6,6,8),z.fit_ids,z.time_predictions,z.calibration_fit_ids),))))
    rejects('nonpositive_prediction_rejected',lambda f:f.update(selection_valid_full_a=World(w.name,w.recipe_hash,(Block(z.query_ids,z.fit_ids,(0.,54.,55.),z.calibration_fit_ids),))))
    disjoint=fixture();disjoint['feature_groups']={i:'Aonly' if i<6 else 'Bonly' for i in range(9)}
    d=diagnose(**disjoint)
    check('no_common_support_no_imputation',lambda:d['cross_population_residual_gap']['decomposition'] is None)
    final=available_gib()
    if final<5.:raise MemoryError('Runtime reserve5GiB')
    report=dict(status='GENERATED_ONLY_CONTRACTS_PASS',checks=checks,count=len(checks),new_fits=0,
                official_label_decodes=0,checkpoint_loads=0,real_data_numeric_executions=0,
                source_sha256=hashlib.sha256(Path(__file__).with_name('source.py').read_bytes()).hexdigest(),
                preimport_free_gib=admitted,final_free_gib=final,native_threads=1,
                resource_limit='Single short stdlib process; sampled RAM admission/final only, no continuous total CPU certificate',
                seconds=time.monotonic()-start)
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':main()
