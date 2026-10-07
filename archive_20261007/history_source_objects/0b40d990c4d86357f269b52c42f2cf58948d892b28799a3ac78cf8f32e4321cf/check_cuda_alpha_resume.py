"""Separate actual-FIT CUDA51-to52 resume evidence; frozen NAS files untouched.

Root launches: python -X utf8 -B check_cuda_alpha_resume.py check --expected-self-sha256 HASH
The check performs52 W/2alpha updates continuously, and its child performs one
resumed W/alpha update. Total actual engineering compute:53 W,3alpha; no query.
"""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_key] = '2'
from pathlib import Path
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import subprocess
import sys
import time
import traceback
import psutil

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'engineering/cuda_alpha/L'
EXPECTED_FREEZE = 'ab1275a3c0b87e61258c99e28af2208683c0b51f9c24d354f4d9e98bd0933e7f'
EXPECTED_FIT = '55fab0509c3a4c274cf17e7256214d2341d976c45e72aa8cf08134f199ff98fd'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_new(path, obj):
    with Path(path).open('x', encoding='utf-8') as handle:
        json.dump(obj, handle, ensure_ascii=False, indent=2, allow_nan=False)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


class AdministrativeStop(RuntimeError):
    pass


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode', choices=['check', 'resume'])
    ap.add_argument('--expected-self-sha256', required=True)
    ap.add_argument('--deadline-epoch', type=float)
    args = ap.parse_args()
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    p = psutil.Process()
    # Record actual self identity before reading data, importing NAS, or any GPU work.
    write_new(OUT / (args.mode + '_DRIVER.json'), {'pid': p.pid, 'created': p.create_time(),
        'exe': p.exe(), 'cmdline': p.cmdline(), 'recorded_utc': datetime.now(timezone.utc).isoformat(),
        'script_sha256': sha(__file__), 'expected_script_sha256': args.expected_self_sha256})
    e = None
    try:
        assert sha(__file__) == args.expected_self_sha256, 'Root-bound separate engineering script hash'
        assert sha(ROOT / 'FREEZE.json') == EXPECTED_FREEZE, 'Actual frozen NAS contract'
        freeze = read(ROOT / 'FREEZE.json')
        assert freeze['kind'] == 'search' and freeze['scope'] == 'repeat_f0_inner'
        assert freeze['no_query_features_in_search'] is True and freeze['query_truth_uploaded'] is False
        assert freeze['packet_sha256'] == {'FIT.pt': EXPECTED_FIT}
        for name, expected in freeze['source_sha256'].items():
            assert Path(name).name == name and sha(ROOT / 'source' / name) == expected, ('frozen source', name)
        assert sha(ROOT / 'packets/FIT.pt') == EXPECTED_FIT, 'Full actual FIT bytes'
        deadline = min(started + 120., args.deadline_epoch if args.deadline_epoch is not None else started + 120.)
        hard_deadline = datetime.fromisoformat(freeze['deadline_utc']).timestamp()
        deadline = min(deadline, hard_deadline)

        def guard():
            if time.time() >= deadline:
                raise AdministrativeStop('120-second engineering or original research update deadline reached')

        guard()
        import torch
        torch.set_num_threads(2); torch.set_num_interop_threads(2)
        sys.path.insert(0, str(ROOT / 'source'))
        from nas_engine import Engine
        from state_tools import digest
        assert torch.cuda.is_available(), 'This evidence specifically requires CUDA'
        fit = torch.load(ROOT / 'packets/FIT.pt', map_location='cpu', weights_only=False)
        assert fit['schema'] == 'raw22_FIT_v1' and fit['scope'] == 'repeat_f0_inner'
        assert fit['raw22'].shape == (1468, 22) and fit['targets'].shape == (1468, 2)
        assert len(fit['ids']) == len(set(fit['ids'])) == 1468
        assert not any(k in fit for k in ('query_y', 'query_targets', 'query_features', 'query_raw22'))
        config = copy.deepcopy(freeze['config']); config['arm'] = 'L'
        binding = {'freeze_sha256': EXPECTED_FREEZE, 'scope': freeze['scope'],
                   'packets': freeze['packet_sha256'], 'arm': 'L'}
        e = Engine(fit, config, binding, device='cuda', max_updates=52)
        assert len(e.A['ids']) == len(e.B['ids']) == 734
        assert not set(e.A['ids']) & set(e.B['ids'])

        def saved(path, value):
            assert not path.exists(), 'No checkpoint/prediction overwrite'
            torch.save(value, path)

        def ab_predictions():
            before = digest(e.computational_state())
            result = {'A_ids': e.A['ids'], 'B_ids': e.B['ids'],
                      'A_prediction': e.predict(e.A['raw22']), 'B_prediction': e.predict(e.B['raw22'])}
            assert digest(e.computational_state()) == before
            return result

        if args.mode == 'resume':
            receipt51 = read(OUT / 'ORIGIN51.json')
            assert receipt51['freeze_sha256'] == EXPECTED_FREEZE
            assert receipt51['script_sha256'] == args.expected_self_sha256
            assert sha(OUT / 'STEP51.pt') == receipt51['checkpoint_sha256']
            state51 = torch.load(OUT / 'STEP51.pt', map_location='cpu', weights_only=False)
            guard(); e.restore(state51, 51)
            assert e.alpha_updates == e.B_gradient_evaluations == 1
            assert digest(e.computational_state()) == receipt51['computational_state_digest']
            guard(); event52 = e.update(); guard()
            terminal = e.snapshot(); predictions = ab_predictions(); guard()
            saved(OUT / 'RESUMED52.pt', terminal)
            saved(OUT / 'RESUMED_AB52.pt', predictions)
            write_new(OUT / 'RESUMED.json', {'pass': True, 'event52': event52,
                'complete_state_digest': digest(terminal), 'computational_state_digest': digest(e.computational_state()),
                'snapshot_sha256': sha(OUT / 'RESUMED52.pt'), 'prediction_sha256': sha(OUT / 'RESUMED_AB52.pt'),
                'actual_this_process_W_updates': 1, 'actual_this_process_alpha_updates': 1,
                'terminal_counts': e.counts, 'query_read': False, 'seconds': time.time()-started})
            return

        with (OUT / 'CONTIGUOUS_EVENTS.jsonl').open('x', encoding='utf-8') as log:
            while e.step < 51:
                guard(); event = e.update()
                log.write(json.dumps(event, allow_nan=False) + '\n')
                guard()
            assert e.alpha_updates == e.B_gradient_evaluations == 1
            state51 = e.snapshot(); saved(OUT / 'STEP51.pt', state51)
            write_new(OUT / 'ORIGIN51.json', {'freeze_sha256': EXPECTED_FREEZE,
                'script_sha256': args.expected_self_sha256, 'checkpoint_sha256': sha(OUT / 'STEP51.pt'),
                'complete_state_digest': digest(state51), 'computational_state_digest': digest(e.computational_state()),
                'counts': e.counts, 'A_ids_sha256': e.split['A_ids_sha256'], 'B_ids_sha256': e.split['B_ids_sha256']})
            guard(); event52 = e.update(); log.write(json.dumps(event52, allow_nan=False) + '\n'); log.flush(); guard()
        assert e.step == 52 and e.alpha_updates == e.B_gradient_evaluations == 2
        expected52 = e.snapshot(); expected_predictions = ab_predictions()
        saved(OUT / 'EXPECTED52.pt', expected52); saved(OUT / 'EXPECTED_AB52.pt', expected_predictions)
        write_new(OUT / 'EXPECTED52.json', {'event52': event52, 'complete_state_digest': digest(expected52),
                  'snapshot_sha256': sha(OUT / 'EXPECTED52.pt'), 'prediction_sha256': sha(OUT / 'EXPECTED_AB52.pt'),
                  'counts': e.counts})
        guard()
        result = subprocess.run([sys.executable, '-X', 'utf8', '-B', str(Path(__file__).resolve()),
                'resume', '--expected-self-sha256', args.expected_self_sha256,
                '--deadline-epoch', str(deadline)], capture_output=True, text=True,
                timeout=max(.1, deadline-time.time()))
        (OUT / 'resume.stdout.log').write_text(result.stdout, encoding='utf-8')
        (OUT / 'resume.stderr.log').write_text(result.stderr, encoding='utf-8')
        if result.returncode != 0 and (OUT / 'resume_SUSPENDED.json').exists():
            raise AdministrativeStop('Fresh-process resume reached its administrative deadline')
        assert result.returncode == 0, result.stderr
        guard()
        resumed = read(OUT / 'RESUMED.json')
        assert resumed['pass'] is True and resumed['event52'] == event52
        assert sha(OUT / 'RESUMED52.pt') == resumed['snapshot_sha256']
        assert sha(OUT / 'RESUMED_AB52.pt') == resumed['prediction_sha256']
        restored52 = torch.load(OUT / 'RESUMED52.pt', map_location='cpu', weights_only=False)
        restored_predictions = torch.load(OUT / 'RESUMED_AB52.pt', map_location='cpu', weights_only=False)
        assert digest(restored52) == digest(expected52) == resumed['complete_state_digest']
        assert resumed['computational_state_digest'] == digest(e.computational_state())
        for role in ('A', 'B'):
            assert restored_predictions[role+'_ids'] == expected_predictions[role+'_ids']
            assert torch.equal(restored_predictions[role+'_prediction'], expected_predictions[role+'_prediction'])
        guard()
        write_new(OUT / 'GATE.json', {'pass': True, 'kind': 'separate_actual_FIT_CUDA_alpha_resume',
            'freeze_sha256': EXPECTED_FREEZE, 'script_sha256': args.expected_self_sha256,
            'original_frozen_sources_unchanged': True, 'FIT_packet_sha256': EXPECTED_FIT,
            'A_rows': 734, 'B_rows': 734, 'split': e.split,
            'freshprocess51_to52_full_state_event_AB_predictions_exact': True,
            'at51_actual_alpha_Adam_age': 1, 'at52_actual_alpha_Adam_age': 2,
            'actual_engineering_W_updates': 53, 'actual_engineering_alpha_updates': 3,
            'actual_engineering_A_row_exposures': 53*128, 'actual_engineering_B_row_exposures': 3*128,
            'terminal_counters': e.counts, 'science_updates': 0, 'query_features_read': False,
            'query_truth_read': False, 'no_original_recipe_or_rows_changed': True,
            'max_wall_seconds': 120, 'seconds': time.time()-started, 'runtime': e.runtime,
            'origin51_checkpoint_sha256': sha(OUT / 'STEP51.pt'),
            'expected52_checkpoint_sha256': sha(OUT / 'EXPECTED52.pt'),
            'resumed52_checkpoint_sha256': sha(OUT / 'RESUMED52.pt'),
            'events_sha256': sha(OUT / 'CONTIGUOUS_EVENTS.jsonl'),
            'scope_limit': 'Engineering replay only; no scientific trajectory repetition or metric selection.'})
        print(json.dumps({'pass': True, 'seconds': time.time()-started, 'W_updates': 53, 'alpha_updates': 3}))
    except (AdministrativeStop, subprocess.TimeoutExpired) as exc:
        if e is not None:
            import torch
            path = OUT / (args.mode + '_SUSPENDED.pt')
            assert not path.exists(); torch.save(e.snapshot(), path)
        write_new(OUT / (args.mode + '_SUSPENDED.json'), {'status': 'ADMINISTRATIVE_STOP', 'reason': str(exc),
                  'model_failure': False, 'gate_pass': False, 'step': None if e is None else e.step,
                  'counts': None if e is None else e.counts, 'seconds': time.time()-started})
        raise
    except Exception as exc:
        write_new(OUT / (args.mode + '_FAILED.json'), {'error': repr(exc), 'traceback': traceback.format_exc(),
                                                    'seconds': time.time()-started})
        raise


if __name__ == '__main__':
    main()
