"""Real-data CPU capacity measurements, not competition accuracy evidence."""
from pathlib import Path
import json
import sys
import threading
import time
import numpy as np
import psutil
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'v20y_final_20260926'))
from core import ALL_FEATURES, read_train
from v20y_model import TARGETS
from learners import fit_predict


def main():
    torch.set_num_threads(1)
    data = read_train(HERE.parent / 'v20y_final_20260926' / 'data')
    protocol_paths = sorted((HERE / 'runs').glob('*/PROTOCOL.json'))
    if protocol_paths:
        protocol = json.loads(protocol_paths[-1].read_text(encoding='utf-8'))
        fold = next(f for f in protocol['fold_tasks'] if f['fold'] == 'dev0')
        tr, va = fold['train'], fold['valid']
    else:
        from sklearn.model_selection import train_test_split, KFold
        dev, _ = train_test_split(np.arange(len(data)), test_size=.25, random_state=26092631)
        t, v = next(KFold(3, shuffle=True, random_state=26092641).split(dev))
        tr, va = dev[t], dev[v]
    x = data.iloc[tr][ALL_FEATURES].to_numpy(float)
    y = data.iloc[tr][TARGETS].to_numpy(float)
    xe = data.iloc[va][ALL_FEATURES].to_numpy(float)
    report = {'purpose': 'real-input throughput and memory; no accuracy/model selection',
              'data_rows': len(data), 'train_rows': len(x), 'eval_rows': len(xe),
              'cpu_threads': 1, 'concurrency_caveat': 'Parent concurrently running up to 3 champion baseline fit workers; not an isolated timing benchmark.',
              'records': [], 'estimates_are_extrapolations': True}
    recipes = [dict(family=f, width=64, depth=0, epochs=3, representation='standard', target='latent')
               for f in ['resmlp', 'residual_mlp', 'feature_attention']]
    recipes.append(dict(family='feature_attention', width=128, depth=1, epochs=2, representation='standard', target='latent'))
    # Repeat after lazy optimizer imports to separate process startup overhead.
    recipes.append(dict(family='resmlp', width=64, depth=0, epochs=3, representation='standard', target='latent'))
    process = psutil.Process()
    for run_index, recipe in enumerate(recipes):
        stop = threading.Event()
        observed = [process.memory_info().rss]
        def sample():
            while not stop.wait(.05):
                observed.append(process.memory_info().rss)
        monitor = threading.Thread(target=sample, daemon=True)
        monitor.start()
        began = time.perf_counter()
        try:
            pred, meta = fit_predict(recipe, x, y, xe, feature_names=ALL_FEATURES)
        finally:
            stop.set(); monitor.join()
        elapsed = time.perf_counter() - began
        teacher = meta.get('teacher_seconds', 0.)
        record = {'recipe': recipe, 'run_index': run_index, 'process_warmed': run_index > 0, 'seconds': elapsed, 'process_peak_sampled_rss_bytes': max(observed),
                  'learner': meta, 'prediction_finite': bool(np.isfinite(pred).all()),
                  'linear_time_estimate_seconds': {str(n): teacher + (elapsed - teacher) / recipe['epochs'] * n for n in [120,240,360]},
                  'estimate_limit': 'Includes fixed optimizer/inference overhead; linear extrapolation is approximate and may overestimate. Does not measure accuracy.'}
        report['records'].append(record)
        (HERE / 'PROFILE.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps({k:v for k,v in record.items() if k != 'learner'}), flush=True)


if __name__ == '__main__':
    main()
