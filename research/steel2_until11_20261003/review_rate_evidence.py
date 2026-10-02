"""Aggregate controlled B07 evidence; no prediction rows are exported."""
from pathlib import Path
from datetime import datetime, timezone
import json

ROOT = Path(__file__).resolve().parent

def main():
    reports = []
    for path in sorted((ROOT / 'results').glob('RATE_*.json')):
        result = json.loads(path.read_text('utf-8'))
        curve = json.loads(Path(result['curves_path']).read_text('utf-8'))
        trajectories = {}
        for stage in ('selection', 'refit'):
            trajectories[stage] = {}
            for part in ('clamped_rate', 'Time'):
                rows = [x for x in curve[stage] if x.get('stage') == part]
                trajectories[stage][part] = rows[:2] + rows[-2:] if len(rows) > 4 else rows
        reports.append(dict(
            job_id=result['job_id'], source_hash=result['source_hash'],
            delta_vs_matched_W07=result['score_delta_vs_same_local_parent'],
            outer_Time_WMAPE=result['metrics']['wmape_time'],
            fit_Time_WMAPE=result['train_metrics']['wmape_time'],
            inner_Time_WMAPE=result['selection_metrics']['wmape_time'],
            selected_settings=result['selected_settings'],
            diagnostics={k: curve.get(k) for k in ('selection_diagnostics', 'refit_diagnostics')},
            representative_curves=trajectories))
    evidence = dict(time=datetime.now(timezone.utc).isoformat(),
        official_scores_used=False, development_folds_reused=True,
        scope='Source-specific local controlled supervision evidence; no official prediction guarantee',
        results=reports)
    destination = ROOT / 'reviews' / 'B07_RATE_EVIDENCE.json'
    destination.write_text(json.dumps(evidence, ensure_ascii=False, indent=2)+'\n', 'utf-8')
    for row in reports:
        compact = {k: row[k] for k in ('job_id', 'delta_vs_matched_W07',
            'outer_Time_WMAPE', 'fit_Time_WMAPE', 'inner_Time_WMAPE')}
        compact['epochs'] = row['selected_settings']['epochs']
        compact['rate_epochs'] = row['selected_settings']['rate_epochs']
        compact['diagnostics'] = {}
        for stage, diag in row['diagnostics'].items():
            compact['diagnostics'][stage] = {k: diag.get(k) for k in
                ('chosen_fit_rate', 'initial_Time_gradient', 'guard_counts')}
        compact['Time_curves'] = {k: v['Time'] for k, v in row['representative_curves'].items()}
        print(json.dumps(compact, ensure_ascii=False))

if __name__ == '__main__':
    main()
