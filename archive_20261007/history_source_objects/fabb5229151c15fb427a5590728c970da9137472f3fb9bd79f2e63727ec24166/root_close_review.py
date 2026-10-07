"""Root's completed diagnostic interpretation; no model or metric computation."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json

ROOT = Path(__file__).resolve().parent
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text('utf-8'))
def save(p, v): Path(p).write_text(json.dumps(v, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')

audit = read(ROOT/'AUDIT_COMPLETED.json')
metric = read(ROOT/'METRIC_REVIEW.json')
session = read(ROOT/'SESSION.json')
assert audit['passed'] and metric['passed']
for filename, field in [('SESSION.json','SESSION_sha256'),('METRIC_REVIEW.json','METRIC_REVIEW_sha256'),('COMPLETED.json','COMPLETED_sha256'),('BATCH_PRE_METRIC_GATE.json','BATCH_PRE_METRIC_GATE_sha256')]:
    assert sha(ROOT/filename) == audit[field]
for name, h in session['sources'].items(): assert sha(Path(session['snapshot'])/name) == h
assert audit['optimizer_updates']==0 and audit['encoder_updates']==0 and not audit['source_or_state_or_original_model_changed']
fields = ['max_stationarity','mean_slope_norm','mean_negative_mass','max_signed_weight_L1','kernel_mass_max_error','allowed_support_min']
def compact(entry):
    chunks = entry['chunks']
    return dict(metrics=entry.get('metrics'), floor_fraction=entry.get('floor_fraction'), chunk_count=len(chunks),
        diagnostic_ranges={k:dict(min=min(c[k] for c in chunks),max=max(c[k] for c in chunks)) for k in fields if all(k in c for c in chunks)})
rows=[]
for row in metric['rows']:
    fold=row['fold']; out=ROOT/'results'/('response_'+fold)
    fit=read(out/'FIT_DIAGNOSTICS.json'); query=read(out/'QUERY_DIAGNOSTICS.json')
    qs={mode:compact(dict(chunks=chunks)) for mode,chunks in query['chunks'].items()}
    strong=row['strong_kind']; local=row['modes']['local_linear']; const=row['modes']['constant']
    rows.append(dict(fold=fold, encoder_step=row['encoder_step'], strong_kind=strong, strong_metrics=row['actual_controls'][strong],
        modes=row['modes'], fit={mode:compact(v) for mode,v in fit.items()}, query=qs,
        local_minus_constant_owninner=local['delta_vs_constant'], local_minus_strong_owninner=local['delta_vs_each_control'][strong],
        local_minus_constant_FIT=fit['local_linear']['metrics']['score']-fit['constant']['metrics']['score'],
        old_Iron_unchanged=True, fitted_geometry_not_independent_validation=True,
        source_artifact_evidence={n:sha(out/n) for n in ['RESULT.json','FIT_DIAGNOSTICS.json','QUERY_DIAGNOSTICS.json']}))
review=dict(reviewer='root', root_scientific_review_completed=True, scope='three_fixed_geometry_decoder_diagnostic',
    updated_utc=datetime.now(timezone.utc).isoformat(), completed_folds=3, decoder_outputs=6, optimizer_updates=0, encoder_updates=0,
    audit_sha256=sha(ROOT/'AUDIT_COMPLETED.json'), metric_sha256=sha(ROOT/'METRIC_REVIEW.json'), SESSION_sha256=sha(ROOT/'SESSION.json'),
    rows=rows, interpretation=[
        'Historical V11 query-centered L2 local response is a decoder transfer into fixed learned RNC geometry, not a new algorithm.',
        'Local response changes real functions and has tiny stationarity residuals. Two weak matched-control gains and one loss do not exceed the actual strongest same-fold parent.',
        'dev2 FIT gains while own-inner loses; dev0/dev1 FIT and own-inner gains are small. These observations do not identify ridge, signed weights or lack of GPU as the cause.',
        'FIT chunk exclusion does not remove the encoder dependence on FIT labels. This is an in-FIT diagnostic, not independent validation.',
        'No decoder/geometry/epoch/ridge/temperature was changed after metrics. No outer or original689 confirmation and no full export are warranted.',
        'Independent audit verifies all artifacts, 6 saved inference modes and 9 real normal equations; it does not replay all prior rank trajectories.'
    ], candidate_qualified=False, new_submission_zip=False, no_new_official_score=True,
    audit_scope=dict(fresh_processes=3,saved_modes_exact=6,real_normal_equations=9,full_training_trajectory_rebuilds=0,prior_rank299_reaudited=False),
    next_decision=dict(accepted_for_source_preparation=True, proposal='../rank_geometry_recovery_v1/SUPPORT_SCALE_RISK_CAUSAL_DRAFT.json',
        proposal_sha256=sha(ROOT.parent/'rank_geometry_recovery_v1/SUPPORT_SCALE_RISK_CAUSAL_DRAFT.json'),
        mechanism='same actual warm RNC origin -> paired scalar literal-MAE risk with sampled96 or allFIT-minus-Q32 support',
        why='Current full-bank geometry plus fixed local slope remains weak; paired support-risk change tests training/inference support mismatch without scanning failed decoder parameters.',
        prerequisites=['actual parent AdamW/RNG/parameters unchanged at declared risk transition','full keys retain gradients and whole Q32 is excluded','matched queries, budget and strict resume','real FIT short runtime/RSS gate before independent freeze'],
        new_model_training_started=False, family_failure_claimed=False, hypothesis_not_proven=True))
save(ROOT/'ROOT_CURVE_INTERPRETATION.json',review)
save(ROOT/'ROOT_TERMINAL_REVIEW.json',review)
save(ROOT/'reviewed_jobs.json',dict(root_scientific_review_completed=True,completed_folds=3,decoder_outputs=6,
    source_hashes=session['sources'],root_review_sha256=sha(ROOT/'ROOT_TERMINAL_REVIEW.json'),audit_sha256=sha(ROOT/'AUDIT_COMPLETED.json'),
    reviewed_results={r['fold']:r['source_artifact_evidence'] for r in rows},candidate_qualified=False))
print(json.dumps(dict(passed=True,root_review_sha256=sha(ROOT/'ROOT_TERMINAL_REVIEW.json'),
    inner_delta_vs_constant=[r['local_minus_constant_owninner'] for r in rows],
    inner_delta_vs_strong=[r['local_minus_strong_owninner'] for r in rows],
    FIT_delta=[r['local_minus_constant_FIT'] for r in rows],query_diagnostics=[r['query'] for r in rows]),indent=2))
