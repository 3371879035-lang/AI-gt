"""Root coverage review only; no array/model/data loads or scientific fit."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json

ROOT = Path(__file__).resolve().parent
AUDIT = ROOT / 'line_parent_audit/tangent_audit'

def load(p):
    return json.loads(p.read_text('utf-8-sig'))

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    verified = {}
    def walk(value):
        if isinstance(value, dict):
            if 'path' in value and 'sha256' in value:
                p = Path(value['path'])
                actual = digest(p)
                if actual != value['sha256']:
                    raise AssertionError('Binding drift: ' + str(p))
                verified[str(p)] = actual
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)
    coverage = load(AUDIT / 'COVERAGE_AND_BINDINGS.json')
    historical = load(AUDIT / 'HISTORICAL_PARAMETER_TANGENT.json')
    walk(coverage)
    walk(historical)
    own = []
    for entry in coverage['completed_results']:
        result = load(Path(entry['path']))
        assert result['source_hash'] == entry['source_hash']
        assert result['job_id'] == entry['job_id']
        own.append(result['job_id'])
    tangent = historical['report_linked_tangent_jobs']
    for entry in tangent:
        result = load(Path(entry['path']))
        assert result['sources']['tangent_model.py'] == historical['source_snapshot_sha256']
        assert result['id'] == entry['id']
    review = dict(
        time=datetime.now(timezone.utc).isoformat(),
        status='ROOT_READ_BOUNDED_HISTORY_APPROVED_SOURCE_SYNTHETIC_ONLY',
        actual_source_personally_read=[
            'line_parent_audit/full19/full19_decoder.py',
            'line_parent_audit/full19/common_exp_decoder.py',
            'prior function_space_v3/snapshot/tangent_model.py',
            'prior t2_offset_v4/snapshot/residual_model.py'],
        verified_binding_count=len(verified), verified_bindings=verified,
        own_completed_jobs_verified=own,
        prior_actual_parameter_tangent_jobs_verified=len(tangent),
        bounded_novelty='No completed actual full19 W07 backbone-parameter tangent was found in report-linked inspected evidence. Generic parameter tangent and T2 anchor residual tangent were already completed around different random/fit teacher graphs.',
        cause='B10/B11 exact strong-anchor readout/semantic corrections fit but fail to transfer; B14/B15 CP body optimization starts from a weak function. Test a genuinely different local feature geometry around the lawful strong parent backbone, versus its original-head tangent control.',
        protocol=dict(rank=32, row_chunk=64,
            direction='stable label-independent SHA-derived Rademacher, signs/sqrt32',
            feature='streamed exact JVP of original physical Time with respect to backbone.*; matched original median_head.* control',
            baseline='original X-to-baseline contribution and calibration held fixed',
            scaling='current-fit per-column RMS without centering',
            target='(fitTime-originalTime)/mean_fit_Time',
            objective='mean(abs(residual-Phi beta)) + 0.003/2 * ||beta||2^2',
            optimizer='convex ADMM with primal/dual/stationarity certificate, fail if unconverged',
            selected_settings='zero anchor versus one converged solution; no numerical-iteration epoch selection',
            refit='fresh current-fit parents, RMS and target mean; same fixed solver',
            original_Iron='retained',
            nonpositive_predictions='fail closed; no silent clipping'),
        limits=[
            'Finite rank projection; not full Jacobian, infinite-width NTK, Bayesian posterior median or complete Dream-RSI/RRSI.',
            'Parents already learned current-fit labels, so direction independence does not imply honest OOF features.',
            'No cross-fold parameter or hidden-coordinate alignment or pooled tangent design.',
            'Current development folds have been reused. No new holdout or official benefit claim.',
            'Memory/runtime estimates were conditional; no actual parent JVP benchmark has executed.',
            'L2-penalized LAD protocol replaces the draft conflicting bounded-L1/quadratic wording; no claim that old bounded-LAD helper implements this objective.'],
        implementation_task='parent_tangent_coverage new followup: implementation source and synthetic contracts only',
        real_data_or_model_load_authorized=False,
        bounded_worker_authorized=False, formal_freeze_authorized=False,
        no_new_candidate=True, no_foreign_process_change=True)
    out = ROOT/'reviews/PARENT_TANGENT_COVERAGE_ROOT_REVIEW.json'
    out.write_text(json.dumps(review, ensure_ascii=False, indent=2)+'\n', 'utf-8')
    print(json.dumps(dict(status=review['status'], verified_binding_count=len(verified),
                         own_completed=len(own), prior_completed=len(tangent)), ensure_ascii=False))

if __name__ == '__main__':
    main()
