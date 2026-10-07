"""Verify and archive this experiment's completed or failed evidence, never promote a model."""
from pathlib import Path
import hashlib
import json
import shutil

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
STAGES = {
    'r17': 'structural_dream_20260927_r17_roots',
    'r18': 'structural_dream_20260927_r18_local_leaves',
    'r19': 'structural_dream_20260927_r19_oof_mix',
    'r19b': 'structural_dream_20260927_r19b_oof_mix',
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    counts = {}
    for stage, folder in STAGES.items():
        execution = read(HERE / 'runs' / stage / 'EXECUTION.json')
        if execution['status'] not in ('completed', 'partial'):
            raise ValueError(f'{stage} still running')
        for name, expected in execution['input_sha256'].items():
            if digest(REPO / name) != expected:
                raise ValueError(f'Input changed: {name}')
        source = HERE.parent / folder / 'runs'
        outcomes = []
        for fold in ('dev0', 'dev1'):
            run = source / fold
            batch = read(run / 'BATCH.json')
            for proposal in batch['jobs']:
                job = run / 'jobs' / proposal['id']
                result = read(job / 'result.json')
                if result['proposal'] != proposal:
                    raise ValueError('Proposal differs')
                outcomes.append(result['status'])
                paths = [job / 'result.json']
                if result['status'] == 'completed':
                    path = job / 'prediction.npz'
                    if digest(path) != result['prediction_sha256']:
                        raise ValueError('Prediction differs')
                    paths.append(path)
                for path in paths:
                    target = HERE / 'evidence' / stage / path.relative_to(source)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, target)
            for path in run.glob('*.json'):
                target = HERE / 'evidence' / stage / path.relative_to(source)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
        for name in ('EXECUTION.json', 'PLAN.json'):
            shutil.copyfile(HERE / 'runs' / stage / name, HERE / 'evidence' / stage / name)
        counts[stage] = {status: outcomes.count(status) for status in sorted(set(outcomes))}
    size_run = HERE / 'runs/r19b_size'
    if (size_run / 'EXECUTION.json').exists():
        for name, expected in read(size_run / 'PROTOCOL.json')['source_and_input_sha256'].items():
            if digest(REPO / name) != expected:
                raise ValueError('Size input changed: ' + name)
        outcomes = [read(p)['status'] for p in (size_run / 'jobs').glob('*/result.json')]
        if len(outcomes) != 2 or any(x != 'completed' for x in outcomes):
            raise ValueError('Size check unfinished')
        counts['r19b_size'] = {'completed': 2}
    paths = sorted(path for path in (HERE / 'evidence').rglob('*') if path.is_file())
    payload = {
        'status': 'archived_and_verified',
        'job_outcomes': counts,
        'official_best_pointer_sha256': digest(REPO / 'CURRENT_BEST.json'),
        'files': {str(path.relative_to(HERE)).replace('\\', '/'): digest(path) for path in paths},
        'notes': 'All outcomes retained, including failed R19 adapter jobs. Local predictions are development evidence, not submissions.',
    }
    (HERE / 'EVIDENCE_MANIFEST.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'counts': counts, 'files': len(paths), 'bytes': sum(p.stat().st_size for p in paths)}))


if __name__ == '__main__':
    main()
