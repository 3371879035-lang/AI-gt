from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8-sig"))

original = read("GPU_BENCHMARK.json")
paired = read("GPU_BENCHMARK_TENSOR_DIAGNOSTICS.json")
assert original["status"] == "gpu_engineering_checks_and_measurements_completed"
assert paired["status"] == "paired_diagnostic_transform_checks_and_measurement_completed"
assert all(c["passed"] for c in paired["correctness"])
report = {
    "status": "isolated_XPU_runtime_and_engineering_benchmarks_completed",
    "device": "Intel Arc integrated Graphics on Intel Core Ultra 9 185H",
    "isolated_torch_version": "2.11.0+xpu",
    "isolated_runtime_path": str(HERE / "xpu_packages"),
    "global_python_torch_unchanged": "2.11.0+cpu",
    "official_data_model_training_performed_this_transition": False,
    "full_competition_pipeline_migrated": False,
    "benchmark_inputs": "Random engineering tensors, not official rows, hidden labels, or synthetic pretrained models",
    "historical_frozen_source_modified": False,
    "prediction_loss_aux_gradient_paired_checks": paired["correctness"],
    "diagnostic_optimization_paired_speedups": paired["comparisons"],
    "speed_measurement_limit": "Five timed synchronized steps per condition under contemporaneous load; not a sustained speed or score guarantee",
    "original_code_larger_batch_speedup_vs_CPU_one_thread": 1.87,
    "original_code_larger_batch_speedup_vs_CPU_eight_threads": 1.16,
    "small_batch_has_no_universal_GPU_advantage": True,
    "external_pretrained_weights_used": False,
    "other_AI_processes_stopped_or_reconfigured": False,
    "original_report": str(HERE / "GPU_BENCHMARK.json"),
    "paired_diagnostic_report": str(HERE / "GPU_BENCHMARK_TENSOR_DIAGNOSTICS.json"),
}
(HERE / "GPU_TRANSITION_RESULT.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
auth = read("RESOURCE_AUTHORIZATION.json")
auth["task_phase"] = "GPU_runtime_and_engineering_benchmarks_completed_not_full_training_pipeline"
auth["gpu_backend_live_verified"] = True
auth["historical_prediction_dispersion_analysis_permitted"] = True
auth["user_clarification"] = "User means reasonable intervals from historical submitted predictions, not hidden-label reconstruction from score equations."
(HERE / "RESOURCE_AUTHORIZATION.json").write_text(json.dumps(auth, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps({"status": report["status"], "paired_speedups": paired["comparisons"]}, ensure_ascii=False))
