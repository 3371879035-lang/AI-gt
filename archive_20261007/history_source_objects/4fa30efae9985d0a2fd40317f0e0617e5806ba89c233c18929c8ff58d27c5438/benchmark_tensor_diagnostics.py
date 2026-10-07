"""Paired engineering benchmark removing diagnostic-only host synchronizations in memory."""
import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

import benchmark_backend as base

ROOT = Path(__file__).resolve().parent

class TensorDiagnostics(ast.NodeTransformer):
    def __init__(self):
        self.float_calls_removed = 0
        self.numpy_entropy_mean_replaced = 0

    def visit_Call(self, node):
        node = self.generic_visit(node)
        if (isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "np" and node.func.attr == "mean"
                and len(node.args) == 1 and isinstance(node.args[0], ast.Name)
                and node.args[0].id == "entropy"):
            self.numpy_entropy_mean_replaced += 1
            return ast.Call(func=ast.Attribute(
                value=ast.Call(func=ast.Attribute(value=ast.Name(id="torch", ctx=ast.Load()),
                                                  attr="stack", ctx=ast.Load()),
                               args=[node.args[0]], keywords=[]),
                attr="mean", ctx=ast.Load()), args=[], keywords=[])
        if isinstance(node.func, ast.Name) and node.func.id == "float" and len(node.args) == 1:
            self.float_calls_removed += 1
            return node.args[0]
        return node

def optimized_net(np, torch):
    source = base.SOURCE.read_text(encoding="utf-8")
    parsed = ast.parse(source, filename=str(base.SOURCE))
    selected = [node for node in parsed.body if isinstance(node, ast.ClassDef)
                and node.name in {"Attention", "Column", "Net"}]
    transform = TensorDiagnostics()
    tree = transform.visit(ast.Module(body=selected, type_ignores=[]))
    if transform.float_calls_removed != 6 or transform.numpy_entropy_mean_replaced != 1:
        raise RuntimeError("Frozen-source diagnostic transform count mismatch; refusing broad rewrite")
    namespace = {"np": np, "torch": torch, "nn": torch.nn}
    tree = ast.fix_missing_locations(tree)
    exec(compile(tree, str(base.SOURCE) + "::diagnostic_only_tensor_AST", "exec"), namespace)
    return namespace["Net"], {
        "original_source_sha256": hashlib.sha256(base.SOURCE.read_bytes()).hexdigest(),
        "transformed_ast_sha256": hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest(),
        "six_diagnostic_float_tensor_calls_kept_as_device_tensors": transform.float_calls_removed,
        "entropy_numpy_mean_replaced_with_torch_stack_mean": transform.numpy_entropy_mean_replaced,
        "not_changed": ["forward prediction math", "auxiliary loss", "training loss", "PC gradients",
                        "network layers", "parameters", "optimizer", "historical source file"],
        "scope": "in_memory_selected_classes_only"
    }

def paired_correctness(torch, Original, Optimized, device, mechanism):
    left = base.base_net(torch, Original).to(device).train()
    right = base.base_net(torch, Optimized).to(device).train()
    right.load_state_dict(left.state_dict())
    data = tuple(t.to(device) for t in base.data_for(torch, 96, 32))
    l_out, l_aux, l_diag = left(*data[:5], mechanism)
    r_out, r_aux, r_diag = right(*data[:5], mechanism)
    l_loss = (l_out - data[5]).abs().mean() + 0.01 * l_aux
    r_loss = (r_out - data[5]).abs().mean() + 0.01 * r_aux
    l_loss.backward()
    r_loss.backward()
    tolerance = {"rtol": 0.0, "atol": 0.0} if device == "cpu" else {"rtol": 1e-4, "atol": 1e-5}
    torch.testing.assert_close(l_out.detach(), r_out.detach(), **tolerance)
    torch.testing.assert_close(l_aux.detach(), r_aux.detach(), **tolerance)
    torch.testing.assert_close(l_loss.detach(), r_loss.detach(), **tolerance)
    left_grad, right_grad = base.flatten_grads(torch, left), base.flatten_grads(torch, right)
    if left_grad.keys() != right_grad.keys():
        raise RuntimeError("Diagnostic rewrite changed gradient schema")
    for name in left_grad:
        torch.testing.assert_close(left_grad[name], right_grad[name], **tolerance)
    # Host conversion occurs only outside measured steps in this check.
    diag_max = 0.0
    for name in l_diag:
        if name in r_diag:
            value = r_diag[name]
            if torch.is_tensor(value):
                value = float(value.detach().cpu())
            diag_max = max(diag_max, abs(float(l_diag[name]) - float(value)))
    base.sync(torch, device)
    return {"device": device, "mechanism": mechanism,
            "prediction_max_absolute": float((l_out.detach() - r_out.detach()).abs().max().cpu()),
            "auxiliary_max_absolute": float((l_aux.detach() - r_aux.detach()).abs().cpu()),
            "loss_max_absolute": float((l_loss.detach() - r_loss.detach()).abs().cpu()),
            "gradients": base.differences(torch, left_grad, right_grad),
            "diagnostic_max_absolute": diag_max, "tolerance": tolerance, "passed": True}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("cpu", "xpu"), default="xpu")
    parser.add_argument("--target", default=str(ROOT / "xpu_packages"))
    parser.add_argument("--larger", action="store_true")
    args = parser.parse_args()
    output = ROOT / ("GPU_BENCHMARK_TENSOR_DIAGNOSTICS_CPU.json" if args.backend == "cpu"
                     else "GPU_BENCHMARK_TENSOR_DIAGNOSTICS.json")
    start = time.perf_counter()
    report = {"status": "started", "scope": "random_engineering_data_only_no_official_rows",
              "not_a_candidate_or_score": True, "no_frozen_source_changes": True,
              "runtime": {}, "correctness": [], "timings": []}
    try:
        np, torch = base.boot(None if args.backend == "cpu" else args.target)
        torch.set_num_threads(1)
        report["runtime"] = {"python": sys.version, "torch": torch.__version__,
                             "torch_file": str(Path(torch.__file__).resolve()),
                             "xpu_available": bool(hasattr(torch, "xpu") and torch.xpu.is_available()),
                             "backend": args.backend}
        if args.backend == "xpu" and not report["runtime"]["xpu_available"]:
            raise RuntimeError("XPU required and unavailable; no CPU fallback")
        Original, source_hash = base.read_net(np, torch)
        Optimized, transformation = optimized_net(np, torch)
        report["transformation"] = transformation
        for mechanism in ("induced_column", "query_scaling_pc"):
            report["correctness"].append(paired_correctness(torch, Original, Optimized, "cpu", mechanism))
        if args.backend == "xpu":
            report["runtime"]["device_name"] = torch.xpu.get_device_name(0)
            initialization = time.perf_counter()
            torch.ones(1, device="xpu").sum().cpu()
            torch.xpu.synchronize()
            report["xpu_initialization_seconds"] = time.perf_counter() - initialization
            for mechanism in ("induced_column", "query_scaling_pc"):
                report["correctness"].append(paired_correctness(torch, Original, Optimized, "xpu", mechanism))
        sizes = [(96, 32)] + ([(256, 128)] if args.larger else [])
        devices = [("cpu", 1), ("cpu", 8)] if args.backend == "cpu" else [("xpu", 1)]
        deadline = time.perf_counter() + 55
        for support, query in sizes:
            mechanisms = ("induced_column", "query_scaling_pc") if support == 96 else ("induced_column",)
            for mechanism in mechanisms:
                for device, threads in devices:
                    for variant, Net in (("original_host_diagnostics", Original),
                                         ("device_tensor_diagnostics", Optimized)):
                        case = base.timing_case(torch, Net, device, threads, support, query, mechanism, deadline)
                        case["variant"] = variant
                        case["original_historical_float_diagnostics_kept"] = variant == "original_host_diagnostics"
                        case["diagnostic_host_conversion_in_steady_timed_steps"] = variant == "original_host_diagnostics"
                        report["timings"].append(case)
                        base.atomic_json(output, report)
        comparisons = []
        for case in report["timings"]:
            if case["variant"] != "original_host_diagnostics":
                continue
            transformed = next(row for row in report["timings"]
                               if row["variant"] == "device_tensor_diagnostics"
                               and all(row[key] == case[key] for key in
                                       ("device", "cpu_threads", "support_rows", "query_rows", "mechanism")))
            comparisons.append({"device": case["device"], "cpu_threads": case["cpu_threads"],
                                "support": case["support_rows"], "query": case["query_rows"],
                                "mechanism": case["mechanism"],
                                "speedup_original_median_over_tensor_diagnostics_median":
                                    case["median_step_seconds"] / transformed["median_step_seconds"]})
        report["comparisons"] = comparisons
        report["limitations"] = ["Engineering timing only; no accuracy/WMAPE claims.",
                                "Tensor diagnostic values should be converted to host at checkpoint/logging intervals.",
                                "Source diagnostics have no prediction/auxiliary/loss/gradient changes, checked explicitly.",
                                "Historical float-based implementation remains immutable.",
                                "Device synchronization is still explicit before/after each timed training step.",
                                "Finite short measurement depends on current system load; no guaranteed speedup."]
        report["status"] = "paired_diagnostic_transform_checks_and_measurement_completed"
    except Exception as exc:
        report["status"] = "failed_closed"
        report["exception"] = type(exc).__name__ + ": " + str(exc)
        report["traceback"] = traceback.format_exc()
        raise
    finally:
        report["elapsed_seconds"] = time.perf_counter() - start
        base.atomic_json(output, report)
        print(json.dumps({"status": report["status"], "path": str(output),
                          "elapsed_seconds": report["elapsed_seconds"]}, ensure_ascii=False))

if __name__ == "__main__":
    main()

