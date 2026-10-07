"""Task-isolated engineering benchmark; no official rows or competition models are used."""
import argparse
import ast
import copy
import ctypes
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "bold_search_20261002" / "column_origin_v32" / "column_model.py"
DLL_HANDLES = []
PRELOADED_LIBRARIES = []

def boot(target):
    if target:
        target = Path(target).resolve()
        if not target.is_dir():
            raise RuntimeError("Isolated XPU package target does not exist: " + str(target))
        sys.path.insert(0, str(target))
        if hasattr(os, "add_dll_directory"):
            locations = {target, target / "torch" / "lib", target / "Library" / "bin"}
            locations.update(p.parent for p in target.rglob("*.dll"))
            for location in sorted(locations, key=str):
                if location.is_dir():
                    try:
                        DLL_HANDLES.append(os.add_dll_directory(str(location)))
                    except OSError:
                        pass
            # pip --target places Intel runtime outside sys.exec_prefix/Library/bin.
            # Keep this repair scoped to this Python process: PATH plus absolute
            # preloads resolve the native runtime dependencies without copying DLLs
            # or replacing global packages. AddDllDirectory alone failed with 126.
            os.environ["PATH"] = ";".join(str(p) for p in sorted(locations, key=str)
                                          if p.is_dir()) + ";" + os.environ.get("PATH", "")
            for relative in ("Library/bin/sycl8.dll", "torch/lib/c10.dll", "torch/lib/c10_xpu.dll"):
                library = target / relative
                if not library.is_file():
                    raise RuntimeError("Required isolated native runtime missing: " + str(library))
                PRELOADED_LIBRARIES.append(ctypes.WinDLL(str(library)))
    import numpy as np
    import torch
    return np, torch

def atomic_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)

def read_net(np, torch):
    source = SOURCE.read_text(encoding="utf-8")
    parsed = ast.parse(source, filename=str(SOURCE))
    selected = [node for node in parsed.body if isinstance(node, ast.ClassDef)
                and node.name in {"Attention", "Column", "Net"}]
    if {node.name for node in selected} != {"Attention", "Column", "Net"}:
        raise RuntimeError("Expected frozen historical classes are missing")
    module = ast.Module(body=selected, type_ignores=[])
    namespace = {"np": np, "torch": torch, "nn": torch.nn}
    exec(compile(ast.fix_missing_locations(module), str(SOURCE), "exec"), namespace)
    return namespace["Net"], hashlib.sha256(SOURCE.read_bytes()).hexdigest()

def sync(torch, device):
    if device == "xpu":
        torch.xpu.synchronize()

def flatten_grads(torch, model):
    return {n: p.grad.detach().cpu().clone() for n, p in model.named_parameters()
            if p.grad is not None}

def differences(torch, left, right):
    common = sorted(set(left) & set(right))
    if len(common) != len(left) or len(common) != len(right):
        raise RuntimeError("Gradient schemas differ")
    absolute = max((float((left[n] - right[n]).abs().max()) for n in common), default=0.0)
    scale = max((float(left[n].abs().max()) for n in common), default=0.0)
    return {"max_absolute": absolute, "reference_max_absolute": scale,
            "relative_to_global_max": absolute / max(scale, 1e-12),
            "all_finite": all(bool(torch.isfinite(right[n]).all()) for n in common)}

def tiny_correctness(torch, device):
    torch.manual_seed(731)
    cpu = torch.nn.Sequential(torch.nn.Linear(22, 64), torch.nn.GELU(),
                              torch.nn.Linear(64, 32), torch.nn.GELU(),
                              torch.nn.Linear(32, 2))
    other = copy.deepcopy(cpu).to(device)
    x = torch.randn(32, 22)
    y = torch.randn(32, 2)
    left = cpu(x)
    right = other(x.to(device))
    l_loss = (left - y).square().mean()
    r_loss = (right - y.to(device)).square().mean()
    l_loss.backward()
    r_loss.backward()
    gradients = differences(torch, flatten_grads(torch, cpu), flatten_grads(torch, other))
    output_difference = float((left.detach() - right.detach().cpu()).abs().max())
    torch.testing.assert_close(right.detach().cpu(), left.detach(), rtol=1e-4, atol=1e-5)
    if not gradients["all_finite"] or gradients["max_absolute"] > 1e-4:
        raise RuntimeError("Tiny MLP CPU/backend gradient correctness tolerance failed")
    opt_l = torch.optim.AdamW(cpu.parameters(), lr=0.001)
    opt_r = torch.optim.AdamW(other.parameters(), lr=0.001)
    opt_l.step()
    opt_r.step()
    state = differences(torch, cpu.state_dict(),
                        {n: t.detach().cpu() for n, t in other.state_dict().items()})
    if state["max_absolute"] > 1e-4:
        raise RuntimeError("Tiny MLP optimizer CPU/backend tolerance failed")
    sync(torch, device)
    return {"device": device, "output_max_absolute": output_difference,
            "gradients": gradients, "after_optimizer": state, "passed": True}

def data_for(torch, support, query):
    torch.manual_seed(8401 + support + query)
    return (torch.randn(query, 7, 3), torch.nn.functional.one_hot(torch.arange(query) % 2, 3).float(),
            torch.randn(support, 7, 3), torch.nn.functional.one_hot(torch.arange(support) % 2, 3).float(),
            torch.randn(support, 2), torch.randn(query, 2))

def base_net(torch, Net):
    torch.manual_seed(20261003)
    model = Net(categories=2, outputs=2)
    # The original head is zero. A nonzero engineering-only head activates route gradients
    # for CPU/backend correctness comparisons; this state is not a competition model.
    with torch.no_grad():
        model.head[-1].weight.normal_(0.0, 0.01)
    return model

def historical_correctness(torch, Net, device, mechanism):
    data = data_for(torch, 96, 32)
    cpu = base_net(torch, Net).train()
    other = copy.deepcopy(cpu).to(device).train()
    l_out, l_aux, l_diag = cpu(*data[:5], mechanism)
    r_data = tuple(t.to(device) for t in data)
    r_out, r_aux, r_diag = other(*r_data[:5], mechanism)
    ((l_out - data[5]).abs().mean() + 0.01 * l_aux).backward()
    ((r_out - r_data[5]).abs().mean() + 0.01 * r_aux).backward()
    gradients = differences(torch, flatten_grads(torch, cpu), flatten_grads(torch, other))
    output_difference = float((l_out.detach() - r_out.detach().cpu()).abs().max())
    torch.testing.assert_close(r_out.detach().cpu(), l_out.detach(), rtol=1e-3, atol=1e-4)
    if not gradients["all_finite"] or gradients["max_absolute"] > 2e-3:
        raise RuntimeError("Frozen V32 Net CPU/backend gradient tolerance failed")
    sync(torch, device)
    return {"mechanism": mechanism, "support": 96, "query": 32,
            "output_max_absolute": output_difference, "gradients": gradients,
            "cpu_auxiliary": float(l_aux.detach()), "backend_auxiliary": float(r_aux.detach().cpu()),
            "cpu_diagnostics": l_diag, "backend_diagnostics": r_diag,
            "passed": True}

def timing_case(torch, Net, device, threads, support, query, mechanism, deadline):
    torch.set_num_threads(threads)
    begin = time.perf_counter()
    model = base_net(torch, Net).to(device).train()
    data = tuple(t.to(device) for t in data_for(torch, support, query))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    sync(torch, device)
    setup_seconds = time.perf_counter() - begin
    def step():
        optimizer.zero_grad(set_to_none=True)
        out, aux, _ = model(*data[:5], mechanism)
        loss = (out - data[5]).abs().mean() + 0.01 * aux
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        return loss
    first = time.perf_counter()
    first_loss = step()
    sync(torch, device)
    first_seconds = time.perf_counter() - first
    warm = time.perf_counter()
    step()
    sync(torch, device)
    warm_seconds = time.perf_counter() - warm
    elapsed = []
    last_loss = first_loss
    for _ in range(5):
        if time.perf_counter() > deadline and len(elapsed) >= 2:
            break
        sync(torch, device)
        start = time.perf_counter()
        last_loss = step()
        sync(torch, device)
        elapsed.append(time.perf_counter() - start)
    values = sorted(elapsed)
    return {"device": device, "cpu_threads": threads, "mechanism": mechanism,
            "support_rows": support, "query_rows": query, "outputs": 2,
            "parameters": sum(p.numel() for p in model.parameters()),
            "setup_and_host_transfer_seconds": setup_seconds,
            "first_training_step_seconds": first_seconds, "warmup_step_seconds": warm_seconds,
            "measured_steps": len(elapsed), "mean_step_seconds": statistics.mean(elapsed),
            "median_step_seconds": statistics.median(elapsed),
            "min_step_seconds": min(elapsed), "max_step_seconds": max(elapsed),
            "measured_query_rows_per_second": query / statistics.median(elapsed),
            "last_engineering_loss": float(last_loss.detach().cpu()),
            "gpu_synchronized_before_and_after_each_timed_step": device == "xpu",
            "original_historical_float_diagnostics_kept": True,
            "data_transfer_excluded_from_steady_step_timing": True}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default=str(ROOT / "xpu_packages"))
    parser.add_argument("--backend", choices=("cpu", "xpu"), default="xpu")
    parser.add_argument("--cpu-tiny-only", action="store_true")
    parser.add_argument("--larger", action="store_true")
    args = parser.parse_args()
    output = ROOT / ("GPU_BENCHMARK_CPU_TINY.json" if args.cpu_tiny_only else
                     ("GPU_BENCHMARK_CPU_ONLY.json" if args.backend == "cpu" else "GPU_BENCHMARK.json"))
    report = {"status": "started", "scope": "engineering_random_tensors_only_no_official_data",
              "not_a_score_or_candidate": True, "no_pretrained_weights": True,
              "started_local": time.strftime("%Y-%m-%d %H:%M:%S"), "output": str(output),
              "correctness": [], "timings": [],
              "historical_source": str(SOURCE), "old_source_modified": False}
    start = time.perf_counter()
    try:
        np, torch = boot(None if args.cpu_tiny_only or args.backend == "cpu" else args.target)
        torch.set_num_threads(1)
        report["runtime"] = {"python": sys.version, "executable": sys.executable,
                             "torch": torch.__version__, "torch_file": str(Path(torch.__file__).resolve()),
                             "cuda_build": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
                             "xpu_available": bool(hasattr(torch, "xpu") and torch.xpu.is_available()),
                             "xpu_count": torch.xpu.device_count() if hasattr(torch, "xpu") else 0,
                             "isolated_target": None if args.cpu_tiny_only or args.backend == "cpu" else args.target}
        Net, source_hash = read_net(np, torch)
        report["historical_source_sha256"] = source_hash
        report["engineering_init_adaptation"] = "Nonzero head weight std0.01 for nontrivial route-gradient comparison; same CPU-seeded state on all backends. No architecture/source changes."
        report["correctness"].append(tiny_correctness(torch, "cpu"))
        for mechanism in ("induced_column", "query_scaling_pc"):
            report["correctness"].append(historical_correctness(torch, Net, "cpu", mechanism))
        if args.cpu_tiny_only:
            report["status"] = "cpu_engineering_checks_passed_no_gpu_test"
            return
        if args.backend == "xpu":
            if not report["runtime"]["xpu_available"]:
                raise RuntimeError("GPU required: torch.xpu.is_available() is False; CPU fallback prohibited")
            report["runtime"]["device_name"] = torch.xpu.get_device_name(0)
            report["runtime"]["device_properties"] = str(torch.xpu.get_device_properties(0))
            x_start = time.perf_counter()
            # Force initialization and synchronize outside steady-state timing.
            torch.ones(1, device="xpu").sum().cpu()
            torch.xpu.synchronize()
            report["xpu_initialization_seconds"] = time.perf_counter() - x_start
            report["correctness"].append(tiny_correctness(torch, "xpu"))
            for mechanism in ("induced_column", "query_scaling_pc"):
                report["correctness"].append(historical_correctness(torch, Net, "xpu", mechanism))
        deadline = time.perf_counter() + 55
        sizes = [(96, 32)] + ([(256, 128)] if args.larger else [])
        for support, query in sizes:
            mechanisms = ("induced_column", "query_scaling_pc") if support == 96 else ("induced_column",)
            for mechanism in mechanisms:
                devices = (("cpu", 1), ("cpu", 8)) + ((("xpu", 1),) if args.backend == "xpu" else ())
                for device, threads in devices:
                    report["timings"].append(timing_case(torch, Net, device, threads,
                                                        support, query, mechanism, deadline))
                    atomic_json(output, report)
        comparisons = []
        for support, query in sizes:
            mechanisms = ("induced_column", "query_scaling_pc") if support == 96 else ("induced_column",)
            for mechanism in mechanisms:
                subset = [v for v in report["timings"] if v["support_rows"] == support
                          and v["query_rows"] == query and v["mechanism"] == mechanism]
                gpu = next((v for v in subset if v["device"] == "xpu"), None)
                if gpu is None:
                    continue
                for cpu in [v for v in subset if v["device"] == "cpu"]:
                    comparisons.append({"support": support, "query": query, "mechanism": mechanism,
                                        "cpu_threads": cpu["cpu_threads"],
                                        "speedup_cpu_median_over_xpu_median": cpu["median_step_seconds"] / gpu["median_step_seconds"]})
        report["comparisons"] = comparisons
        report["limitations"] = ["Random engineering tensors measure backend correctness/throughput only, not WMAPE.",
                                "Source diagnostics synchronize device frequently; timing preserves actual historical behavior.",
                                "Source extraction covers historical Net/Attention/Column, not full data selection/refit/inference pipeline.",
                                "Integrated GPU shares host RAM/power and measurements depend on contemporaneous aggregate load.",
                                "First-step startup and host transfer are reported separately from warmed step throughput."]
        report["status"] = ("gpu_engineering_checks_and_measurements_completed" if args.backend == "xpu"
                            else "cpu_engineering_checks_and_measurements_completed_no_gpu_test")
    except Exception as exc:
        report["status"] = "failed_closed"
        report["exception"] = type(exc).__name__ + ": " + str(exc)
        report["traceback"] = traceback.format_exc()
        raise
    finally:
        report["elapsed_seconds"] = time.perf_counter() - start
        atomic_json(output, report)
        print(json.dumps({"status": report["status"], "path": str(output),
                          "elapsed_seconds": report["elapsed_seconds"]}, ensure_ascii=False))

if __name__ == "__main__":
    main()

