"""Bind the first six GP outcomes; this is a partial review, not a new job."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ("E255_TargetSchemaInteractionGP", "E256_TargetSchemaAdditiveGPControl")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def optimizer_summary(curves):
    summaries = []
    for stage in ("selection", "refit"):
        for row in curves[stage]:
            for target in row["fit_optimizer_traces"]:
                trace = target["optimizer_trace"]
                objectives = [v["log_marginal_loss"] for v in trace if "log_marginal_loss" in v]
                statuses = [v for v in trace if "optimizer_success" in v]
                if not objectives or len(statuses) != 1:
                    raise ValueError("Missing actual optimization trace/status")
                summaries.append(dict(stage=stage, target=target["target"],
                    first_objective=objectives[0], last_objective=objectives[-1],
                    last_five_objective_evaluations=objectives[-5:],
                    optimizer_status=statuses[0], kernel_theta=target["kernel_theta"],
                    evaluations_not_accepted_iterations=True))
    return summaries


def main():
    target = ROOT / "REVIEW_13A.json"
    if target.exists():
        raise FileExistsError("Immutable partial review already exists")
    observed = []
    lookup = {}
    for experiment in EXPERIMENTS:
        for fold in ("dev0", "dev1", "dev2"):
            path = ROOT / "results" / f"{experiment}__{fold}.json"
            value = json.loads(path.read_text("utf-8"))
            if value["status"] != "completed":
                raise ValueError("Cannot review unfinished result")
            curve_path = Path(value["curves_path"])
            curves = json.loads(curve_path.read_text("utf-8"))
            lookup[experiment, fold] = value
            observed.append(dict(job_id=value["job_id"], experiment_id=experiment,
                fold=fold, source_hash=value["source_hash"], result_sha256=digest(path),
                curves_sha256=digest(curve_path), model_sha256=value["model_sha256"],
                dataset_sha256=value["dataset_sha256"], protocol_sha256=value["protocol_sha256"],
                parent_recipe_hash=value["parent_recipe_hash"],
                delta=value["score_delta_vs_same_local_parent"], metrics=value["metrics"],
                parent_metrics=value["parent_metrics"], train_metrics=value["train_metrics"],
                selection_metrics=value["selection_metrics"], settings=value["selected_settings"],
                optimization=optimizer_summary(curves),
                same_checkpoint_steps=value["same_checkpoint_steps"]))
    controls = []
    for fold in ("dev0", "dev1", "dev2"):
        interaction = lookup[EXPERIMENTS[0], fold]
        additive = lookup[EXPERIMENTS[1], fold]
        if any(interaction[k] != additive[k] for k in
               ("dataset_sha256", "protocol_sha256", "parent_recipe_hash")):
            raise ValueError("Mismatched control provenance")
        controls.append(dict(fold=fold,
            interaction_minus_additive=interaction["metrics"]["score"] - additive["metrics"]["score"],
            interaction_iron_parent_delta=50 * (interaction["parent_metrics"]["wmape_iron"] - interaction["metrics"]["wmape_iron"]),
            interaction_time_parent_delta=50 * (interaction["parent_metrics"]["wmape_time"] - interaction["metrics"]["wmape_time"]),
            comparison_same_fold_same_target_schema=True))
    review = dict(time=datetime.now(timezone.utc).isoformat(), batch=13,
        status="PARTIAL: six of twelve; all-field and log-link controls pending at inspection",
        observed=observed, controls=controls,
        findings=[
            "All six inspected runs lose matched local W07. Interaction GP deltas are -.330347/-.282867/-.337880 points; both Iron and Time lose the parent across three folds. There is no reliable new candidate.",
            "Interaction covariance beats its additive-only control by +1.590884/+1.625144/+1.795873 local points. This confirms useful joint-field representation relative to this underfitting control, not a W07 improvement or proof of physical interactions.",
            "Interaction-GP train96.61-96.68/query95.91-96.07 retains a generalization gap. All twelve inspected interaction target-stage optimizers hit the 45-iteration cap; additive Time converges on all six target-stage fits while additive Iron also hits the cap. These are valid budget-limited approximations, not evidence of full optimization convergence or an implementation failure.",
            "Marginal likelihood decreases substantially; recent objective evaluations change little on some fits. These evaluations include trial steps and are not accepted-iterate learning curves. Additional iterations alone would not establish a structural gain.",
            "Uncentered RBF field covariances have nonzero fit mean; their higher-order products contain lower-order effects. Learned pair/triple variances cannot identify the true physical interaction order. Some field lengthscales and variances touch bounds; this is a limitation, not justification to sweep bounds.",
            "No new fit starts during this short check: existing all-field/log-link controls are unfinished and memory admission reports zero slots. Running jobs without a new result are not treated as failed."
        ],
        conditional_next_proposal=dict(status="NOT IMPLEMENTED OR QUEUED",
            mechanism="Fit-centered per-field ANOVA covariance, not hyperparameter rotation",
            cause="The useful interaction-vs-additive contrast persists, but uncentered products mix interaction orders and all inspected interaction fits remain below the local parent.",
            fit_scope="Each marginal kernel is centered using only its current fit reference; query centering uses that fixed reference, never query population or labels. Recompute centering and its derivatives when fit hyperparameters change.",
            tests_required=["PSD and brute-product covariance", "finite-difference centered hypergradients", "query-population isolation", "current-fit refit centering", "nominal category invariance", "exact save/load"],
            qualification="Feature centering does not imply orthogonal effects under a correlated joint feature distribution. Read remaining controls before selecting the next freeze."),
        limitations=dict(LOCAL_ONLY=True, reused_development=True,
            no_untouched_confirm=True, official_scores_used=False,
            complete_paper_Dream_RSI_RRSI=False, code_designed_by_Codex=True))
    with target.open("x", encoding="utf-8") as output:
        json.dump(review, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")
    ledger = ROOT / "reviewed_jobs.json"
    reviewed = json.loads(ledger.read_text("utf-8"))
    for row in observed:
        if row["job_id"] not in reviewed:
            reviewed.append(row["job_id"])
    temporary = ledger.with_suffix(".json.partial")
    temporary.write_text(json.dumps(reviewed, indent=2) + "\n", "utf-8")
    os.replace(temporary, ledger)
    print(json.dumps(dict(reviewed=len(reviewed), inspected=len(observed), controls=controls)))


if __name__ == "__main__":
    main()
