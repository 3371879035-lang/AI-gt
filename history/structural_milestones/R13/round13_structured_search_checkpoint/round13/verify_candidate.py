"""Replay the fixed R13 candidate on one real outer fold, without searching.

Uses a cached R8 fold if present; otherwise refits only this fold. Reconstructs
the R10 latent-only prior using saved genuine inner-OOF offsets, then applies
the fixed mixed-generator correction. R12's scale correction is not composed.
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
from pathlib import Path
import sys,json,time,hashlib
ROOT=Path(__file__).resolve().parent;WORK=ROOT.parent
sys.path.insert(0,str(WORK/'round10'))
from env10 import FEATURES,load_data,fold_indices,Round8Regressor
from candidate10 import LatentOnlyRegressor
sys.path.insert(0,str(ROOT/'generator'))
from mixed_generator_model import MixedGeneratorCorrection
import numpy as np,pandas as pd,joblib
from threadpoolctl import threadpool_limits

FOLDS=3;SEED=20261031;FOLD=0;TOLERANCE=1e-8

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def metrics(y,p):
    loss=np.abs(y-p).sum(0);ratio=loss/y.sum(0)
    return {'score':float(100-50*(ratio[0]+ratio[1])),
            'iron_wmape':float(ratio[0]),'time_wmape':float(ratio[1]),
            'iron_mae_tonnes':float(loss[0]/len(y)),'time_mae_minutes':float(loss[1]/len(y))}

def difference(a,b):return float(np.max(np.abs(np.asarray(a)-np.asarray(b))))

def main():
    start=time.perf_counter();data=load_data();test=load_data('test');X=data[FEATURES]
    y=data[['tap_iron','tap_time_len']].to_numpy()
    tr,va=fold_indices(FOLDS,SEED,len(y))[FOLD]
    context=pd.concat([X,test[FEATURES]],ignore_index=True)
    if len(context)!=3302 or list(context.columns)!=FEATURES:
        raise AssertionError('Unexpected released input context')
    cache_path=WORK/'round10/cache'/f'base_{FOLDS}_{SEED}_{FOLD}.joblib'
    inner_path=WORK/'round9/results/crossfit'/f'crossfit_{FOLDS}_{SEED}_{FOLD}.npz'
    prior_path=WORK/'round10/results/round10_final_oof.npz'
    reference_path=ROOT/'generator/combined_oof.npz'
    inner=np.load(inner_path);prior_oof=np.load(prior_path);reference=np.load(reference_path)
    np.testing.assert_array_equal(inner['train_indices'],tr)
    np.testing.assert_array_equal(inner['validation_indices'],va)
    np.testing.assert_array_equal(inner['train_actual'],y[tr])
    np.testing.assert_array_equal(inner['actual'],y[va])
    np.testing.assert_array_equal(prior_oof['actual'],y)
    np.testing.assert_array_equal(reference['actual'],y)
    prefix=f'{FOLDS}fold_{SEED}'
    np.testing.assert_array_equal(reference[prefix+'_coverage'],np.ones(len(y),dtype=int))
    offset=np.array(inner['calibration_base'],copy=True)
    if offset.shape!=y[tr].shape or not np.isfinite(offset).all():
        raise AssertionError('Invalid saved inner-OOF offset')
    with threadpool_limits(limits=1):
        if cache_path.exists():
            cached=joblib.load(cache_path)
            np.testing.assert_array_equal(cached['tr'],tr);np.testing.assert_array_equal(cached['va'],va)
            baseline=cached['model'];baseline_source='existing_outer_fold_cache'
        else:
            baseline=Round8Regressor().fit(X.iloc[tr],y[tr])
            baseline_source='rebuilt_this_outer_fold_from_training_rows_only'
        base_prediction=baseline.predict(X.iloc[va])
        prior=LatentOnlyRegressor(step=.25).fit(X.iloc[tr],y[tr],base=baseline,inner_offset=offset)
        prior_prediction=prior.predict(X.iloc[va])
        correction=MixedGeneratorCorrection().fit(X.iloc[tr],y[tr],baseline,context)
        replayed=correction.predict(X.iloc[va],prior)
        new_delta=base_prediction*np.expm1(correction.log_delta(X.iloc[va]))
        explicit_composition=prior_prediction+new_delta
    expected=reference[prefix+'_candidate'][va]
    prior_expected=prior_oof[prefix+'_latent'][va]
    base_expected=prior_oof[prefix+'_baseline'][va]
    errors={'baseline_vs_saved_r8':difference(base_prediction,base_expected),
            'rebuilt_r10_latent_vs_saved_r10':difference(prior_prediction,prior_expected),
            'public_predict_vs_explicit_r10_plus_new_delta':difference(replayed,explicit_composition),
            'replayed_candidate_vs_saved_candidate':difference(replayed,expected)}
    if not np.isfinite(replayed).all() or (replayed<=0).any():
        raise AssertionError('Nonfinite or nonpositive candidate predictions')
    if max(errors.values())>TOLERANCE:raise AssertionError(json.dumps(errors))
    # Algebraic check against accidentally adding the previous R12 scale term.
    # This is a composition audit, not evaluation or selection of a new model.
    hypothetical_stacked=reference[prefix+'_round12'][va]+new_delta
    stacked_difference=difference(replayed,hypothetical_stacked)
    if stacked_difference<=TOLERANCE:raise AssertionError('R12-stacking exclusion was not distinguishable')
    replay_metrics=metrics(y[va],replayed);expected_metrics=metrics(y[va],expected)
    result={'passed':True,'version':'round13_fixed_candidate_single_outer_fold_replay',
            'folds':FOLDS,'seed':SEED,'fold':FOLD,'train_rows':len(tr),'validation_rows':len(va),
            'train_indices':tr.tolist(),'validation_indices':va.tolist(),
            'baseline_source':baseline_source,'baseline_cache_path':str(cache_path.relative_to(WORK)),
            'inner_offset_source':str(inner_path.relative_to(WORK)),'inner_offset_kind':'genuine_saved_three_fold_inner_OOF',
            'context_rows':len(context),'context_columns':FEATURES,'no_sample_id_or_labels_in_context':True,
            'prior':'candidate10.LatentOnlyRegressor(step=0.25)',
            'correction':'mixed_generator_model.MixedGeneratorCorrection',
            'composition':'R10 latent prior + R8 baseline * expm1(fixed new generator log delta)',
            'r12_scale_correction_added':False,
            'maximum_absolute_differences':errors,'absolute_tolerance':TOLERANCE,
            'distance_from_hypothetical_r12_stacked_composition':stacked_difference,
            'replayed_metrics':replay_metrics,'saved_candidate_metrics':expected_metrics,
            'score_absolute_difference':abs(replay_metrics['score']-expected_metrics['score']),
            'finite_positive_predictions':True,'indices_labels_and_coverage_aligned':True,'thread_limit':1,
            'input_hashes':{str(path.relative_to(WORK)):digest(path) for path in [inner_path,prior_path,reference_path]},
            'seconds':time.perf_counter()-start,'search_performed':False,
            'scope':'Meaningful fixed composition replay on one outer validation fold. This does not independently re-evaluate candidate selection or establish a new CV score.'}
    destination=ROOT/'results/candidate_replay_verification.json';destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k not in ['train_indices','validation_indices','context_columns','input_hashes']},indent=2))

if __name__=='__main__':main()
