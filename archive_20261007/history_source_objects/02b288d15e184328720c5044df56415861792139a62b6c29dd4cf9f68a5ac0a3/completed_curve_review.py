"""Local read-only evidence review of completed conditional_energy_v2 segments.

No model/teacher weights, training code imports, SSH, scoring reward writes, or
candidate selection. Only the three explicitly allowed own-inner metric packets
may supply truth. FIT WMAPE is a saved aggregate until an independent decoder
audit provides its own evidence; query WMAPE is independently recomputed here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
ARMS = ('transformer_mae', 'picnn_gap', 'picnn_implicit_mae')
SCOPES = tuple(f'repeat_f{fold}_inner' for fold in range(3))
RUNGS = (0, 500, 2000, 6000, 12000, 20000)
SEGMENT = re.compile(r'^(repeat_f[012]_inner)_(transformer_mae|picnn_gap|picnn_implicit_mae)__to(\d{5})$')
FLOAT_ATOL = 1e-10  # Serialization/numeric identity only; never a scientific noise floor.


class EvidenceError(ValueError):
    pass


def _sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha(path: Path) -> str:
    return _sha_bytes(path.read_bytes())


def _read_json(path: Path) -> dict:
    return json.loads(path.read_bytes().decode('utf-8-sig'))


def _ids_hash(ids) -> str:
    return _sha_bytes('\n'.join(str(i) for i in ids).encode())


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise EvidenceError(message)


def _finite_vector(value, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    _assert(result.shape == (2,) and np.isfinite(result).all(), name+' must be a finite two-target vector')
    return result


def dual_wmape(truth: np.ndarray, prediction: np.ndarray) -> dict:
    """Both original-unit targets, equal target weighting, with explicit denominators."""
    y, p = np.asarray(truth, dtype=np.float64), np.asarray(prediction, dtype=np.float64)
    _assert(y.ndim == 2 and y.shape[1] == 2 and len(y)>0 and y.shape == p.shape,
            'Original-unit truth/prediction shape must be matched [N,2]')
    _assert(np.isfinite(y).all() and np.isfinite(p).all() and (y>0).all() and (p>0).all(),
            'Finite positive original-unit truth and predictions required')
    denominator = np.abs(y).sum(0)
    numerator = np.abs(y-p).sum(0)
    w = numerator/denominator
    return dict(wmape_by_target=w.tolist(), mean_dual_wmape=float(w.mean()),
                local_proxy_score=float(100.-50.*w.sum()),
                absolute_error_sum_by_target=numerator.tolist(),
                absolute_truth_sum_by_target=denominator.tolist(), rows=len(y))


def fit_metric_from_saved(eval_record: dict, fit_y: np.ndarray, units: np.ndarray) -> dict:
    """Use receipt-bound saved WMAPE; check its FIT-unit/denominator algebra.

    This is not an independent row-prediction recomputation. Multiplying saved
    WMAPE by FIT truth sums reconstructs its implied numerator, not new evidence.
    """
    y = np.asarray(fit_y, dtype=np.float64)
    _assert(y.ndim == 2 and y.shape[1] == 2 and len(y)>0 and np.isfinite(y).all() and (y>0).all(),
            'FIT packet physical labels must be finite positive [N,2]')
    u = _finite_vector(units, 'FIT units')
    _assert((u>0).all(), 'FIT units must be positive')
    w = _finite_vector(eval_record['FIT_wmape_by_target'], 'Saved FIT WMAPE')
    _assert((w>=0).all(), 'Saved FIT WMAPE cannot be negative')
    _assert(eval_record.get('FIT_only') is True and eval_record.get('FIT_rows') == len(y),
            'FIT evaluation must refer to exactly this legal FIT partition')
    denominator = np.abs(y).sum(0)
    implied_numerator = w*denominator
    normalized_mae = float((implied_numerator/u).sum()/(2*len(y)))
    saved_mae = float(eval_record['FIT_original_unit_normalized_MAE'])
    _assert(math.isfinite(saved_mae) and abs(saved_mae-normalized_mae)<=FLOAT_ATOL*(1+abs(saved_mae)),
            'Saved FIT WMAPE and normalized physical MAE disagree under the actual FIT units')
    _assert(math.isfinite(float(eval_record['FIT_loss'])), 'Nonfinite arm-specific FIT objective')
    return dict(wmape_by_target=w.tolist(), mean_dual_wmape=float(w.mean()),
                local_proxy_score=float(100.-50.*w.sum()), rows=len(y),
                absolute_truth_sum_by_target=denominator.tolist(),
                implied_absolute_error_sum_from_saved_WMAPE=implied_numerator.tolist(),
                saved_normalized_physical_MAE=saved_mae,
                normalized_physical_MAE_identity_check=True,
                FIT_units_equal_mean_targets=bool(np.allclose(u,y.mean(0),rtol=1e-12,atol=1e-12)),
                arm_specific_FIT_objective=float(eval_record['FIT_loss']),
                metric_source='receipt-bound saved FIT_wmape_by_target',
                FIT_row_predictions_independently_recomputed=False,
                independent_postbatch_decoder_audit_pending=True)


def _classify(curve: list, issues: list) -> dict:
    observations, hints = [], []
    if issues:
        observations.append('Artifact, scope, finite-value, or metric consistency checks failed.')
        return dict(category='artifact_or_metric_problem', observations=observations,
                    evidence_issues=issues, implementation_cause_proven=False,
                    unique_training_cause_proven=False)
    if len(curve)<2:
        return dict(category='insufficient_completed_curve', observations=[],
                    unique_training_cause_proven=False)
    first, final = curve[0], curve[-1]
    best = min(curve,key=lambda p:p['own_inner']['mean_dual_wmape'])
    fit_change = final['FIT']['mean_dual_wmape']-first['FIT']['mean_dual_wmape']
    inner_change = final['own_inner']['mean_dual_wmape']-first['own_inner']['mean_dual_wmape']
    backtrack = final['own_inner']['mean_dual_wmape']-best['own_inner']['mean_dual_wmape']
    category = 'mixed_or_flat_observed_curve'
    if fit_change<0 and best['step']<final['step'] and backtrack>0:
        category='FIT_inner_separation_observed'
        observations.append('FIT dual WMAPE fell while own-inner worsened after an earlier best completed point.')
        hints.append('Consistent with training/generalization separation on reused own-inner; not proof of overfitting or a unique mechanism.')
    elif fit_change<0 and inner_change<0:
        category='joint_improvement_observed'
        observations.append('FIT and own-inner dual WMAPE both improved over the observed trajectory.')
    elif fit_change>=0 and inner_change>=0:
        observations.append('No net improvement on either comparable mean dual WMAPE over the observed trajectory.')
    if len(curve)>=3:
        tail=curve[-3:]
        fit_tail=[p['FIT']['mean_dual_wmape'] for p in tail]
        inner_tail=[p['own_inner']['mean_dual_wmape'] for p in tail]
        if all(b<a for a,b in zip(fit_tail,fit_tail[1:])) and all(b<a for a,b in zip(inner_tail,inner_tail[1:])):
            hints.append('Both last observed intervals still improved; an exhausted training trajectory is not established. This is consistent with remaining training potential, not causal proof.')
    objective0, objective1 = first['FIT']['arm_specific_FIT_objective'], final['FIT']['arm_specific_FIT_objective']
    if final['arm']=='picnn_gap' and objective1<objective0 and fit_change>=0:
        observations.append('Energy gap decreased without net FIT WMAPE improvement; the optimized gap and evaluation risk differ.')
        hints.append('An objective/risk mismatch is consistent with these observations; gap is not NLL and does not guarantee WMAPE improvement.')
    return dict(category=category, observations=observations, interpretation_hints=hints,
                first_step=first['step'], final_step=final['step'],
                descriptive_best_own_inner_step=best['step'],
                FIT_mean_dual_WMAPE_change=fit_change, own_inner_mean_dual_WMAPE_change=inner_change,
                own_inner_regression_from_best=backtrack,
                unique_training_cause_proven=False, implementation_cause_proven=False,
                replicated_training_noise_calibrated=False, noise_floor_claimed=False)


def _diagnostics(fit_records: list, trace: list | None, result: dict) -> dict:
    diagnostics=[d for record in fit_records for d in record.get('chunk_diagnostics',[])]
    numeric={}
    for name in ('stationarity','minimum_target_hessian','maximum_solver_iterations','adjoint_residual'):
        values=[float(d[name]) for d in diagnostics if name in d]
        if values:
            _assert(np.isfinite(values).all(), 'Nonfinite saved solver diagnostic: '+name)
            numeric[name]=dict(minimum=min(values),maximum=max(values),observations=len(values))
    info=dict(saved_FIT_solver_diagnostics=numeric,
              full_training_trace_locally_available=trace is not None,
              declared_gradient_and_prediction_finite=result.get('model_gradients_and_predictions_finite'),
              solver_tolerances_changed=False,
              allocation_is_not_active_capacity=True)
    if trace is not None:
        _assert(len(trace)==result.get('trace_rows'), 'Training trace length does not match the completed receipt')
        _assert([row.get('step') for row in trace]==list(range(1,result['completed_steps']+1))
                and all(row.get('arm')==result['arm'] for row in trace),
                'Training trace steps/arm do not match this completed trajectory')
        norms=[float(row['preclip_gradient_norm']) for row in trace]
        _assert(np.isfinite(norms).all() and (np.asarray(norms)>=0).all(), 'Invalid recorded gradient norm')
        info['preclip_gradient_norm']=dict(minimum=min(norms),maximum=max(norms),
                                          mean=float(np.mean(norms)),rows=len(norms),
                                          fraction_above_fixed_clip_10=float(np.mean(np.asarray(norms)>10.)))
        info['all_saved_gradient_finite_flags']=all(row.get('all_gradients_finite') is True for row in trace)
        _assert(info['all_saved_gradient_finite_flags'],'Recorded training gradient-finite check failed')
    else:
        info['gradient_diagnostic_limit']='The full remote STAGES.json trace has not been downloaded; its gradient norms cannot be inferred from a receipt flag.'
    if 'stationarity' in numeric:
        info['reported_stationarity_within_frozen_1e_minus_10_gate']=numeric['stationarity']['maximum']<=1e-10
        _assert(info['reported_stationarity_within_frozen_1e_minus_10_gate'],
                'A saved FIT solver diagnostic exceeds the frozen stationarity gate')
    if 'minimum_target_hessian' in numeric:
        info['reported_Hessian_within_frozen_strong_convexity_gate']=numeric['minimum_target_hessian']['minimum']>=1.-2e-10
        _assert(info['reported_Hessian_within_frozen_strong_convexity_gate'],
                'A saved FIT solver diagnostic violates the frozen strong-convexity gate')
    return info


def _cache_metrics(state: dict, report: dict) -> dict:
    entries={}
    for chain,entry in state.get('chains',{}).items():
        for point in entry.get('points',[]):
            entries[(entry.get('scope'),entry.get('arm'),point.get('step'))]=point
    for entry in report.get('chains',[]):
        for point in entry.get('all_completed_points',[]):
            entries.setdefault((entry.get('scope'),entry.get('arm'),point.get('step')),point)
    return entries


def _point(root: Path, folder: Path, step: int, result: dict, packet: dict,
           truth: dict, cache: dict, receipt: dict | None) -> tuple[dict,dict]:
    prediction_path=folder/f'prediction{step:05d}.npz'
    fit_path=folder/f'FIT_EVAL{step:05d}.json'
    with np.load(prediction_path,allow_pickle=False) as p:
        _assert(set(p.files)=={'query_ids','prediction'}, 'Unexpected prediction NPZ schema')
        ids, prediction = p['query_ids'],p['prediction']
        _assert(np.array_equal(ids,truth['query_ids']) and np.array_equal(ids,np.asarray(packet['query_ids'])),
                'Prediction/own-inner truth/packet IDs or order do not match')
        metric=dual_wmape(truth['query_y'],prediction)
    fit_eval=_read_json(fit_path)
    _assert(fit_eval.get('objective')==result['arm'], 'FIT evaluation belongs to a different arm')
    fit=fit_metric_from_saved(fit_eval,packet['fit_y_physical'].numpy(),packet['fit_units'].numpy())
    hashes=dict(prediction_sha256=_sha(prediction_path),FIT_evaluation_sha256=_sha(fit_path))
    if receipt is not None:
        for key,value in hashes.items():
            _assert(receipt.get(key)==value, 'Checkpoint artifact hash differs from completed remote receipt: '+key)
    cached=cache.get((result['scope'],result['arm'],step))
    checks={}
    if cached:
        for key,actual in [('score',metric['local_proxy_score']),('wmape_iron',metric['wmape_by_target'][0]),
                           ('wmape_time',metric['wmape_by_target'][1])]:
            _assert(key in cached and abs(float(cached[key])-actual)<=FLOAT_ATOL*(1+abs(actual)),
                    'Cached controller metric differs from independent own-inner recomputation: '+key)
            checks[key]=True
    point=dict(scope=result['scope'],arm=result['arm'],seed=result['seed'],step=step,
               packet_sha256=result['packet_sha256'],query_ids_sha256=_ids_hash(packet['query_ids']),
               **hashes,FIT=fit,own_inner=dict(**metric,independently_recomputed_from_saved_npz=True,
                                            evidence='LOCAL ONLY: reused own-inner'),
               cached_controller_metric_checks=checks,
               inner_minus_FIT_WMAPE_by_target=(np.asarray(metric['wmape_by_target'])-np.asarray(fit['wmape_by_target'])).tolist(),
               inner_minus_FIT_mean_dual_WMAPE=metric['mean_dual_wmape']-fit['mean_dual_wmape'],
               gap_is_descriptive_not_a_causal_proof=True)
    return point,fit_eval


def _matched(point: dict, baseline: dict) -> dict:
    for key in ('scope','seed','step','packet_sha256','query_ids_sha256'):
        _assert(point[key]==baseline[key], 'Non-matching PICNN/Transformer comparison: '+key)
    return dict(scope=point['scope'],step=point['step'],PICNN_arm=point['arm'],
                control='transformer_mae',same_FIT_query_data_and_seed=True,
                PICNN_minus_transformer_FIT_WMAPE_by_target=(np.asarray(point['FIT']['wmape_by_target'])-np.asarray(baseline['FIT']['wmape_by_target'])).tolist(),
                PICNN_minus_transformer_own_inner_WMAPE_by_target=(np.asarray(point['own_inner']['wmape_by_target'])-np.asarray(baseline['own_inner']['wmape_by_target'])).tolist(),
                PICNN_minus_transformer_own_inner_local_score=point['own_inner']['local_proxy_score']-baseline['own_inner']['local_proxy_score'],
                same_parameter_allocation_does_not_establish_same_active_capacity=True,
                strong_parent_comparison=False,official_score_gain_claimed=False,
                replicated_training_noise_calibrated=False)


def _immutable_json(path: Path, content: dict) -> str:
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        previous=_read_json(path)
        _assert(previous.get('review_fingerprint')==content['review_fingerprint'],
                'Existing immutable review has another evidence fingerprint')
        return _sha(path)
    raw=(json.dumps(content,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf-8')
    temporary=path.with_name(path.name+f'.{os.getpid()}.partial')
    with temporary.open('xb') as stream:
        stream.write(raw);stream.flush();os.fsync(stream.fileno())
    try:
        os.link(temporary,path)  # Atomic creation; cannot overwrite another review.
    except FileExistsError:
        previous=_read_json(path)
        _assert(previous.get('review_fingerprint')==content['review_fingerprint'], 'Immutable output race differs')
    finally:
        temporary.unlink()
    return _sha(path)


def run_review() -> dict:
    """Review local completed segments once; safe to call repeatedly from a watcher.

    Pending segments return no fabricated curve. Output is evidence-fingerprinted
    immutable JSON under this phase's reviews/completed_curves directory only.
    This function never writes STATE/REPORT, decisions, rewards, or training data.
    """
    root=ROOT
    freeze=_read_json(root/'FREEZE.json')
    _assert(freeze.get('schema')=='conditional_energy_v2_freeze', 'Different experiment phase')
    freeze_hash=_sha(root/'FREEZE.json')
    source_hashes=freeze['source_hashes']
    for name,value in source_hashes.items():
        _assert(Path(name).name==name and _sha(root/'source'/name)==value,'Frozen source bytes differ: '+name)
    state=_read_json(root/'STATE.json') if (root/'STATE.json').exists() else {}
    report=_read_json(root/'REPORT.json') if (root/'REPORT.json').exists() else {}
    cache=_cache_metrics(state,report)
    active_chains=[dict(chain=key,scope=value.get('scope'),arm=value.get('arm'),
                        status=value.get('status'),completed_steps=value.get('steps'),
                        target=value.get('target')) for key,value in state.get('chains',{}).items()
                   if value.get('scope') in SCOPES and value.get('arm') in ARMS
                   and value.get('status') in ('queued','running','interrupted_preserved','implementation_failed')]
    packet_entries={entry['scope']:entry for entry in freeze['packets']}
    _assert(set(packet_entries)==set(SCOPES),'Exactly three lawful own-inner packets required')
    packet_cache,truth_cache={},{}
    segments, pending, failed = {},[],[]
    results=root/'results'
    folders=sorted(results.iterdir()) if results.exists() else []
    for folder in folders:
        match=SEGMENT.fullmatch(folder.name)
        if not folder.is_dir() or match is None:
            continue
        if not (folder/'RESULT.json').exists():
            if (folder/'FAILED.json').exists():
                failed.append(dict(segment=folder.name,evidence_file=str(folder/'FAILED.json'),
                                   error=_read_json(folder/'FAILED.json')))
            else:pending.append(dict(segment=folder.name,status='no_local_completed_receipt'))
            continue
        result_path=folder/'RESULT.json';result=_read_json(result_path)
        scope,arm,target=match.group(1),match.group(2),int(match.group(3))
        entry=packet_entries[scope]
        segment=dict(id=folder.name,scope=scope,arm=arm,completed_steps=result.get('completed_steps'),
                     receipt_sha256=_sha(result_path),points=[],fit_records=[],issues=[],result=result,folder=folder)
        segments[folder.name]=segment
        try:
            _assert(result.get('id')==folder.name and result.get('scope')==scope and result.get('arm')==arm,
                    'Receipt identity/scope/arm differs from local segment')
            _assert(target in RUNGS[1:] and result.get('completed_steps')==target, 'Receipt target/step differs')
            _assert(result.get('source_hashes')==source_hashes and result.get('packet_sha256')==entry['sha256'],
                    'Completed segment does not bind this frozen source/data phase')
            _assert(result.get('seed')==freeze['seed_base']+int(scope.split('_')[1][1:]), 'Non-matching fold initialization seed')
            _assert(result.get('query_truth_physically_absent') is True and result.get('query_truth_accessed') is False,
                    'Worker query isolation receipt is invalid')
            _assert(result.get('model_initialization')=='from_scratch_not_legacy_episode_state', 'A legacy/teacher-origin result is prohibited')
            initial=result.get('initial_steps')
            _assert(type(initial) is int and initial in RUNGS and 0<=initial<target,'Invalid initial segment step')
            steps=[step for step in RUNGS if (step==0 and initial==0) or initial<step<=target]
            missing=[str(folder/name) for step in steps for name in
                     (f'prediction{step:05d}.npz',f'FIT_EVAL{step:05d}.json') if not (folder/name).is_file()]
            if missing:
                pending.append(dict(segment=folder.name,status='pending_local_artifact_download',missing=missing))
                segment['pending']=True;continue
            if scope not in packet_cache:
                packet_path=root/'input_packets'/entry['file']
                _assert(Path(entry['file']).name==entry['file'] and _sha(packet_path)==entry['sha256'],'Sanitized packet bytes changed')
                packet=torch.load(packet_path,map_location='cpu',weights_only=True)
                _assert(packet.get('schema')=='conditional_energy_FIT_only_packet_v2' and packet.get('scope')==scope,
                        'A non-matching packet, old T2 model, or other scope is prohibited')
                _assert(packet.get('query_truth_physically_absent') is True and not set(packet['fit_ids'])&set(packet['query_ids']),
                        'Invalid legal FIT/query separation')
                _assert('model_state' not in packet and 'optimizer_state' not in packet and 'query_y' not in packet,
                        'Legacy weights or query labels are prohibited in the worker packet')
                packet_cache[scope]=packet
                truth_path=root.parent/'metric_only'/f'{scope}.npz'
                with np.load(truth_path,allow_pickle=False) as value:
                    _assert(set(value.files)=={'query_ids','query_y'}, 'Unexpected local own-inner truth schema')
                    ids=value['query_ids']
                    _assert(np.array_equal(ids,np.asarray(packet['query_ids'])), 'Metric-only truth is a non-matching scope/order')
                    truth_cache[scope]=dict(query_ids=ids.copy(),query_y=value['query_y'].copy(),sha256=_sha(truth_path))
            packet,truth=packet_cache[scope],truth_cache[scope]
            segment['truth_sha256']=truth['sha256']
            job_path=root/'jobs'/(folder.name+'.json')
            if job_path.exists():
                _assert(_sha(job_path)==result.get('job_sha256'),'Local job differs from the remote completed receipt')
            receipts={r['step']:r for r in result.get('checkpoint_records',[])}
            _assert(set(receipts)==set(steps), 'Remote checkpoint receipt points differ from the actual segment schedule')
            for step in steps:
                point,fit=_point(root,folder,step,result,packet,truth,cache,receipts[step])
                segment['points'].append(point);segment['fit_records'].append(fit)
            trace_path=folder/'STAGES.json';trace=None
            if trace_path.exists():
                _assert(_sha(trace_path)==result.get('trace_sha256'),'Downloaded training trace hash differs')
                trace=_read_json(trace_path)
            segment['diagnostics']=_diagnostics(segment['fit_records'],trace,result)
            if trace_path.exists():segment['trace_sha256']=_sha(trace_path)
        except (EvidenceError,KeyError,ValueError,TypeError,OSError) as error:
            segment['issues'].append(dict(type=type(error).__name__,message=str(error)))
    chains={}
    for segment in segments.values():
        if segment.get('pending') or segment['issues']:
            continue
        key=(segment['scope'],segment['arm'])
        chain=chains.setdefault(key,{})
        for point in segment['points']:
            if point['step'] in chain:
                previous=chain[point['step']]
                if previous['prediction_sha256']!=point['prediction_sha256'] or previous['FIT_evaluation_sha256']!=point['FIT_evaluation_sha256']:
                    segment['issues'].append(dict(type='EvidenceError',message='Conflicting repeated same-chain checkpoint'))
            else:chain[point['step']]=point
    partial_family=not all((scope,arm) in chains and chains[(scope,arm)]
                           for scope in SCOPES for arm in ARMS)
    reviews=[]
    for name,segment in segments.items():
        if segment.get('pending'):
            continue
        scope,arm=segment['scope'],segment['arm']
        curve=[p for step,p in sorted(chains.get((scope,arm),{}).items()) if step<=segment['completed_steps']]
        comparisons=[]
        missing_matches=[]
        if arm!='transformer_mae':
            controls=chains.get((scope,'transformer_mae'),{})
            for point in curve:
                baseline=controls.get(point['step'])
                if baseline:comparisons.append(_matched(point,baseline))
                else:missing_matches.append(dict(scope=scope,step=point['step'],control='transformer_mae',status='pending_matched_completed_point'))
        else:
            for other in ARMS[1:]:
                alternatives=chains.get((scope,other),{})
                for point in curve:
                    candidate=alternatives.get(point['step'])
                    if candidate:comparisons.append(_matched(candidate,point))
                    else:missing_matches.append(dict(scope=scope,step=point['step'],PICNN_arm=other,status='pending_matched_completed_point'))
        dependencies=dict(helper_sha256=_sha(Path(__file__)),freeze_sha256=freeze_hash,
                          segment_receipt_sha256=segment['receipt_sha256'],truth_sha256=segment.get('truth_sha256'),
                          curve_artifacts=[(p['step'],p['prediction_sha256'],p['FIT_evaluation_sha256']) for p in curve],
                          matched_artifacts=[(scope,p['PICNN_arm'],p['step']) for p in comparisons],
                          matched_receipts=sorted(s['receipt_sha256'] for s in segments.values()
                                                  if s['scope']==scope and not s.get('pending') and not s['issues']),
                          trace_sha256=segment.get('trace_sha256'),issues=segment['issues'])
        fingerprint=_sha_bytes(json.dumps(dependencies,sort_keys=True,allow_nan=False).encode())
        analysis=_classify(curve,segment['issues'])
        content=dict(schema='completed_curve_readonly_review_v1',review_fingerprint=fingerprint,
                     created_at_utc=datetime.now(timezone.utc).isoformat(),segment=name,scope=scope,arm=arm,
                     completed_steps=segment['completed_steps'],evidence_dependencies=dependencies,
                     all_observed_completed_points=curve,matched_PICNN_transformer_comparisons=comparisons,
                     pending_matched_comparisons=missing_matches,training_curve_interpretation=analysis,
                     gradient_solver_diagnostics=segment.get('diagnostics',{}),
                     local_only=True,reused_own_inner_only=True,official_test_truth_accessed=False,
                     old_T2_weights_or_nonmatching_teacher_scope_accessed=False,
                     candidate_selection_or_feedback_reward_modified=False,
                     same_allocation_does_not_imply_same_active_capacity=True,
                     independent_decoder_audit_pending=True,strong_parent_gain_claimed=False,
                     unique_training_cause_proven=False,noise_floor_claimed=False,
                     checkpoint_curve_partial_across_three_folds=partial_family)
        output=root/'reviews'/'completed_curves'/name/(fingerprint+'.json')
        output_hash=_immutable_json(output,content)
        reviews.append(dict(segment=name,scope=scope,arm=arm,review_path=str(output),review_sha256=output_hash,
                            category=analysis['category'],completed_points=len(curve),
                            matched_PICNN_transformer_points=len(comparisons),
                            own_inner_scores=[dict(step=p['step'],FIT_score=p['FIT']['local_proxy_score'],
                                                   own_inner_score=p['own_inner']['local_proxy_score']) for p in curve]))
    _assert(_sha(root/'FREEZE.json')==freeze_hash,'Frozen definition changed during review')
    for source_name,expected in source_hashes.items():
        _assert(_sha(root/'source'/source_name)==expected,'Frozen source changed during review: '+source_name)
    return dict(schema='completed_curve_review_run_v1',completed_segment_reviews=reviews,
                pending_local_segments=pending,failed_local_segments=failed,
                state_pending_or_active_chains=active_chains,
                state_label=state.get('state'),observed_completed_scopes=sorted({s['scope'] for s in segments.values()
                                           if not s.get('pending') and not s['issues']}),
                all_three_folds_have_completed_evidence=all(any(scope==key[0] for key in chains) for scope in SCOPES),
                complete_three_fold_family_conclusion=False,local_only=True,
                independent_decoder_audit_pending=True,training_or_SSH_started=False,
                candidate_selection_or_feedback_reward_modified=False)


def self_test() -> dict:
    """Foreground synthetic metric/counterexample checks; no real data or training."""
    checks={}
    y=np.asarray([[10.,1.],[20.,2.],[30.,3.]])
    p=np.asarray([[12.,1.2],[18.,1.8],[36.,3.6]])
    metric=dual_wmape(y,p)
    _assert(np.allclose(metric['wmape_by_target'],[1/6,1/6],rtol=0,atol=1e-14),'Known dual-WMAPE arithmetic')
    checks['known_original_unit_dual_WMAPE']=metric
    saved=dict(FIT_rows=3,FIT_only=True,FIT_wmape_by_target=[.2,.4],
               FIT_original_unit_normalized_MAE=.3,FIT_loss=777.)
    fitted=fit_metric_from_saved(saved,y,y.mean(0))
    _assert(abs(fitted['local_proxy_score']-70.)<1e-12 and fitted['arm_specific_FIT_objective']==777.,
            'An energy objective cannot be treated as a WMAPE or score')
    checks['objective_units_not_subtracted_from_WMAPE']=True
    changed_units=fit_metric_from_saved(dict(saved,FIT_original_unit_normalized_MAE=.6),y,np.asarray([10.,1.]))
    _assert(abs(changed_units['local_proxy_score']-70.)<1e-12
            and changed_units['FIT_units_equal_mean_targets'] is False,
            'Different normalization units must not change the comparable saved WMAPE score')
    checks['nonmean_FIT_units_not_confused_with_WMAPE']=True
    for kind,broken in [('negative_prediction',-p),('nonfinite_prediction',np.full_like(p,np.nan))]:
        try:dual_wmape(y,broken)
        except EvidenceError:checks[kind+'_rejected']=True
        else:raise AssertionError(kind+' was accepted')
    bad=dict(saved,FIT_original_unit_normalized_MAE=.9)
    try:fit_metric_from_saved(bad,y,y.mean(0))
    except EvidenceError:checks['inconsistent_FIT_aggregate_rejected']=True
    else:raise AssertionError('Wrong physical MAE/WMAPE identity accepted')
    curve=[]
    for step,fw,iw in [(0,.3,.2),(500,.2,.1),(2000,.1,.12),(6000,.05,.14)]:
        curve.append(dict(step=step,arm='transformer_mae',FIT=dict(mean_dual_wmape=fw,arm_specific_FIT_objective=fw),
                          own_inner=dict(mean_dual_wmape=iw)))
    interpretation=_classify(curve,[])
    _assert(interpretation['category']=='FIT_inner_separation_observed' and interpretation['unique_training_cause_proven'] is False,
            'Observed FIT/inner separation must not become a causal proof')
    checks['separation_without_causal_proof']=interpretation
    a=dict(scope=SCOPES[0],seed=263003,step=500,packet_sha256='a',query_ids_sha256='b',arm='picnn_gap',
           FIT=dict(wmape_by_target=[.1,.2]),own_inner=dict(wmape_by_target=[.15,.25],local_proxy_score=80.))
    b=dict(a,arm='transformer_mae',scope=SCOPES[1])
    try:_matched(a,b)
    except EvidenceError:checks['nonmatching_fold_comparison_rejected']=True
    else:raise AssertionError('Different-fold comparison accepted')
    b=dict(a,arm='transformer_mae',step=2000)
    try:_matched(a,b)
    except EvidenceError:checks['nonmatching_step_comparison_rejected']=True
    else:raise AssertionError('Different-step comparison accepted')
    b=dict(a,arm='transformer_mae',FIT=dict(wmape_by_target=[.12,.21]),
           own_inner=dict(wmape_by_target=[.2,.3],local_proxy_score=75.))
    paired=_matched(a,b)
    _assert(abs(paired['PICNN_minus_transformer_own_inner_local_score']-5.)<1e-12
            and np.allclose(paired['PICNN_minus_transformer_own_inner_WMAPE_by_target'],[-.05,-.05],rtol=0,atol=1e-14),
            'Matched contrast direction/score units')
    checks['matched_same_fold_same_step_contrast']=paired
    fingerprint=_sha_bytes(json.dumps(dict(helper_sha256=_sha(Path(__file__)),checks=checks),sort_keys=True).encode())
    record=dict(schema='completed_curve_synthetic_checks_v1',review_fingerprint=fingerprint,
                passed=True,checks=checks,actual_FIT_or_query_truth_read=False,
                training_started=False,GPU_used=False,SSH_used=False)
    output=ROOT/'reviews'/'completed_curves'/'synthetic_self_test'/(fingerprint+'.json')
    result_hash=_immutable_json(output,record)
    return dict(passed=True,checks=len(checks),path=str(output),sha256=result_hash,
                actual_FIT_or_query_truth_read=False,training_started=False,GPU_used=False)


def main() -> None:
    parser=argparse.ArgumentParser(description='Review saved local completed curves; never launches training')
    parser.add_argument('--self-test',action='store_true',help='Synthetic foreground consistency checks only')
    args=parser.parse_args()
    print(json.dumps(self_test() if args.self_test else run_review(),ensure_ascii=False,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
