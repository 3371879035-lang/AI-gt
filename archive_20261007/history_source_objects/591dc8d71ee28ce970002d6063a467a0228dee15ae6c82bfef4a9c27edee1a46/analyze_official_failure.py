"""Post-hoc diagnosis of frozen predictions; does not train or select a recipe."""
from pathlib import Path
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from run import CHAMPION, TARGETS, read_train, metrics, sha


def main():
    run = HERE / 'runs/cpu_v2_01'
    labels = read_train(CHAMPION / 'data')[TARGETS].to_numpy(float)
    nodes = ['r00_2_173cc10cb907', 'r02_5_0d1ab90afe3b', 'r02_1_6520a7e7ad0e']
    report = {'scope': 'post-hoc pooled three-development-fold diagnosis; no new fits',
              'script_sha256': sha(__file__), 'records': [], 'input_hashes': {},
              'limitations': ['Not an official raw-attention ablation.',
                             'Architecture, epochs and weight decay differ jointly.',
                             'These rows have been used in historical research.']}
    for node in nodes:
        result = json.loads((run / 'jobs' / node / 'result.json').read_text(encoding='utf-8'))
        parts = {k: [] for k in ['y', 'baseline', 'raw', 'submitted_recipe', 'valid']}
        for fold in ['dev0', 'dev1', 'dev2']:
            ap = run / 'jobs' / node / (fold + '.npz')
            bp = run / 'baseline' / (fold + '.npz')
            report['input_hashes'][str(ap.relative_to(HERE))] = sha(ap)
            report['input_hashes'][str(bp.relative_to(HERE))] = sha(bp)
            with np.load(ap) as a, np.load(bp) as b:
                assert np.array_equal(a['valid'], b['valid'])
                for key, value in [('y', labels[a['valid']]), ('valid', a['valid']),
                                   ('baseline', b['pred']), ('raw', a['raw']),
                                   ('submitted_recipe', a['pred'])]:
                    parts[key].append(value.copy())
        p = {k: np.concatenate(v) for k, v in parts.items()}
        assert len(np.unique(p['valid'])) == len(p['valid']) == 2065
        scores = {k: metrics(p['y'], p[k]) for k in ['baseline', 'raw', 'submitted_recipe']}
        assert abs(scores['submitted_recipe']['score'] - scores['baseline']['score']
                   - result['outcome']['delta_score']) < 1e-10
        details = {}
        for i, target in enumerate(['iron', 'time']):
            detail = {}
            base_error = p['baseline'][:, i] - p['y'][:, i]
            for name in ['baseline', 'raw', 'submitted_recipe']:
                error = p[name][:, i] - p['y'][:, i]
                detail[name] = {'mae': float(np.mean(np.abs(error))),
                                'signed_bias': float(np.mean(error)),
                                'median_absolute_error': float(np.median(np.abs(error))),
                                'fraction_worse_than_baseline': float(np.mean(np.abs(error) > np.abs(base_error) + 1e-8))}
            details[target] = detail
        record = {'node': node, 'recipe': result['recipe'], 'scores': scores,
                  'per_target': details}
        if result['recipe']['family'] == 'feature_attention':
            record['raw_vs_baseline_delta'] = scores['raw']['score'] - scores['baseline']['score']
            record['postprocessing_vs_raw_delta'] = scores['submitted_recipe']['score'] - scores['raw']['score']
        report['records'].append(record)
    path = HERE / 'FAILURE_DECOMPOSITION_20260927.json'
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report['records'], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
