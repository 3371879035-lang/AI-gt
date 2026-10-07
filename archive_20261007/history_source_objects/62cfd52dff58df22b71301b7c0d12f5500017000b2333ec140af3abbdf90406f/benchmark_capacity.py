"""Short synthetic CPU training benchmark; not a competition experiment."""
import argparse
import ctypes
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time


def worker(width, layers):
    import torch
    from torch import nn

    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    batch, hours, channels, patch = 16, 672, 16, 16

    class Probe(nn.Module):
        def __init__(self):
            super().__init__()
            self.project = nn.Linear(channels * patch, width)
            self.position = nn.Parameter(torch.zeros(1, hours // patch, width))
            block = nn.TransformerEncoderLayer(
                width, 8, dim_feedforward=width * 4,
                dropout=0.1, batch_first=True,
            )
            self.encoder = nn.TransformerEncoder(
                block, layers, enable_nested_tensor=False
            )
            self.head = nn.Linear(width, 2)

        def forward(self, x):
            x = x.reshape(x.shape[0], hours // patch, channels * patch)
            return self.head(self.encoder(self.project(x) + self.position).mean(1))

    model = Probe().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, foreach=False)
    x = torch.randn(batch, hours, channels)
    y = torch.randn(batch, 2)
    durations = []
    for step in range(7):
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.l1_loss(model(x), y)
        loss.backward()
        optimizer.step()
        seconds = time.perf_counter() - started
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite benchmark loss")
        if step >= 2:
            durations.append(seconds)

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [
            (name, ctypes.c_size_t) for name in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage",
            )
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ProcessMemoryCounters), ctypes.c_ulong
    ]
    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    if not psapi.GetProcessMemoryInfo(
        kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb
    ):
        raise ctypes.WinError(ctypes.get_last_error())

    result = {
        "kind": "synthetic_compute_probe_not_model_validation",
        "torch_version": torch.__version__, "device": "cpu", "threads": 8,
        "width": width, "layers": layers,
        "parameters": sum(p.numel() for p in model.parameters()),
        "batch": batch, "input_hours": hours, "input_channels": channels,
        "patch_hours": patch, "tokens": hours // patch,
        "warmup_steps": 2, "timed_steps": len(durations),
        "step_seconds": durations,
        "median_step_seconds": statistics.median(durations),
        "mean_step_seconds": statistics.mean(durations),
        "peak_process_working_set_mib": counters.PeakWorkingSetSize / 1024**2,
        "estimated_2754_sample_epoch_seconds": statistics.mean(durations) * math.ceil(2754 / batch),
        "limitations": "Random resident tensors; no data loading, validation, long-run thermal effects, or R1 implementation. Epoch estimate is arithmetic only.",
    }
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int)
    parser.add_argument("--layers", type=int)
    args = parser.parse_args()
    if args.width:
        worker(args.width, args.layers)
    else:
        results = []
        for width, layers in [(128, 6), (256, 4), (384, 4)]:
            completed = subprocess.run(
                [sys.executable, __file__, "--width", str(width), "--layers", str(layers)],
                check=True, capture_output=True, text=True,
            )
            row = json.loads(completed.stdout)
            results.append(row)
            print(json.dumps(row), flush=True)
        Path(__file__).with_name("benchmark_results.json").write_text(
            json.dumps(results, indent=2), encoding="utf-8"
        )
