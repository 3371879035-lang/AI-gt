"""Isolated hardware benchmark; no competition files, labels, or models are used."""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--isolated', action='store_true')
args = parser.parse_args()
_dll_handles = []
if args.isolated:
    deps = ROOT / 'deps'
    sys.path.insert(0, str(deps))
    # Intel runtime wheels installed with --target put native runtimes here.
    for directory in [deps / 'Library' / 'bin', deps / 'torch' / 'lib', deps / 'bin']:
        if directory.is_dir():
            os.environ['PATH'] = str(directory) + os.pathsep + os.environ.get('PATH', '')
            _dll_handles.append(os.add_dll_directory(str(directory)))

report = {
    'purpose': 'synthetic_compute_benchmark_only_not_competition_training',
    'competition_data_used': False,
    'external_weights_used': False,
    'global_environment_modified': False,
    'python': sys.executable,
    'python_version': platform.python_version(),
    'isolated': args.isolated,
    'cases': [],
}

try:
    import torch
    from torch import nn

    report['torch'] = torch.__version__
    report['torch_path'] = torch.__file__
    if args.isolated and not Path(torch.__file__).resolve().is_relative_to((ROOT / 'deps').resolve()):
        raise RuntimeError('Isolated dependency installation is not ready; refusing a global CPU fallback as an XPU benchmark')
    report['xpu_available'] = torch.xpu.is_available()
    report['xpu_device_count'] = torch.xpu.device_count()
    if report['xpu_available']:
        report['xpu_device_name'] = torch.xpu.get_device_name(0)
        report['xpu_device_properties'] = str(torch.xpu.get_device_properties(0))
    print(json.dumps({k: v for k, v in report.items() if k != 'cases'}, ensure_ascii=False), flush=True)

    class FeatureAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(21, 64) * 0.02)
            self.bias = nn.Parameter(torch.zeros(21, 64))
            layer = nn.TransformerEncoderLayer(64, 4, 128, dropout=0, batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
            self.head = nn.Linear(64, 2)

        def forward(self, x):
            tokens = x.unsqueeze(-1) * self.weight + self.bias
            return self.head(self.encoder(tokens).mean(1))

    torch.manual_seed(731)
    x = torch.randn(128, 21)
    y = torch.randn(128, 2)
    constructors = {
        'mlp_3x256': lambda: nn.Sequential(nn.Linear(21, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 2)),
        'feature_attention_2x64': FeatureAttention,
    }

    def synchronize(device):
        if device == 'xpu':
            torch.xpu.synchronize()

    for name, constructor in constructors.items():
        torch.manual_seed(101)
        template = constructor().train()
        torch.set_num_threads(1)
        reference = copy.deepcopy(template)
        reference_prediction = reference(x)
        reference_loss = (reference_prediction - y).square().mean()
        reference_loss.backward()
        reference_gradients = torch.cat([p.grad.reshape(-1) for p in reference.parameters()])
        devices = [('cpu', 1, False), ('cpu', 8, False), ('cpu', 16, False)]
        if report['xpu_available']:
            devices.extend([('xpu', 1, False), ('xpu', 1, True)])
        for device, threads, mixed in devices:
            row = {'workload': name, 'batch': 128, 'device': device, 'cpu_threads': threads, 'precision': 'amp_fp16' if mixed else 'fp32'}
            try:
                torch.set_num_threads(threads)
                model = copy.deepcopy(template).to(device)
                data, target = x.to(device), y.to(device)
                with torch.autocast(device_type=device, dtype=torch.float16, enabled=mixed):
                    pred = model(data)
                    loss = (pred - target).square().mean()
                loss.backward()
                synchronize(device)
                grad = torch.cat([p.grad.detach().cpu().reshape(-1) for p in model.parameters()])
                row['forward_max_abs_error_vs_cpu_fp32'] = float((pred.detach().cpu() - reference_prediction.detach()).abs().max())
                row['gradient_max_abs_error_vs_cpu_fp32'] = float((grad - reference_gradients).abs().max())
                row['gradient_finite'] = bool(torch.isfinite(grad).all())
                optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

                def step():
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=device, dtype=torch.float16, enabled=mixed):
                        result = model(data)
                        objective = (result - target).square().mean()
                    objective.backward()
                    optimizer.step()

                for _ in range(8):
                    step()
                synchronize(device)
                durations = []
                for _ in range(3):
                    start = time.perf_counter()
                    for _ in range(30):
                        step()
                    synchronize(device)
                    durations.append((time.perf_counter() - start) / 30)
                row['step_seconds_repeats'] = durations
                row['median_step_seconds'] = sorted(durations)[1]
                row['status'] = 'completed'
            except Exception:
                row['status'] = 'failed'
                row['traceback'] = traceback.format_exc()
            report['cases'].append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            (ROOT / ('XPU_BENCHMARK.json' if args.isolated else 'GLOBAL_CPU_BENCHMARK.json')).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        del template
        if report['xpu_available']:
            torch.xpu.empty_cache()
    report['status'] = 'completed'
except Exception:
    report['status'] = 'failed'
    report['traceback'] = traceback.format_exc()
finally:
    target_path = ROOT / ('XPU_BENCHMARK.json' if args.isolated else 'GLOBAL_CPU_BENCHMARK.json')
    target_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'status': report['status'], 'report': str(target_path)}, ensure_ascii=False), flush=True)
