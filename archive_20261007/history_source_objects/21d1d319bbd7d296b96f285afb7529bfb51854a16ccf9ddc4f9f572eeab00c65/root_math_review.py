"""Root's reviewed equations and boundaries; this does not freeze or run jobs."""
from pathlib import Path
from datetime import datetime, timezone
import json
import hashlib

ROOT = Path(__file__).resolve().parent
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    old = ROOT.parent.parent / "bold_search_20261002/local_linear_origin_v11/snapshot/llf_model.py"
    assert sha(old) == "553f31a7078aea675c9cf49f9954715ea76c5ad60cf5ab7fc6a464bf9bd54d91"
    report = dict(schema="root_fixed_geometry_response_mathematical_review_v1",
        at_utc=datetime.now(timezone.utc).isoformat(), historical_equation_source=str(old), historical_source_sha256=sha(old),
        source_reviewed_sha256=sha(ROOT / "response.py"), test_source_reviewed_sha256=sha(ROOT / "test_response.py"),
        mathematical_equations_accepted=True, source_selfcontained_dependency_gate_pending=True,
        equation="min[a,b] .5*sum_i w_i*(t_i-a-(z_i-zq)'b)^2 + .5*.1*||b||^2",
        equivalent_centered_equation="mu=sum(w*z)/sum(w),m=sum(w*t)/sum(w); C=sum w*(z-mu)(z-mu)',c=sum w*(z-mu)*(t-m); b=(C+.1I)^-1*c, a=m+(zq-mu)'b",
        intercept_penalized=False, kernel_temperature=2, key_dimension=64, ridge=0.1,
        local_weights="h_i=w_i/sum(w)+w_i*(z_i-mu)'*(C+.1I)^-1*(zq-mu)",
        claims=[
            "The centered equation is the historical V11 free-intercept weighted normal equation. Original kernel mass differs from1 only at floating point precision; constant mode uses the original unchanged rowwise reduction.",
            "Positive ridge gives a unique slope solve for rank-deficient covariance; the response remains an L2 mean, not an L1 median. The affine fixture verifies the declared ridge shrinkage, not exact affine reproduction at positive ridge.",
            "Equivalent label weights preserve total mass but may be negative. Extrapolation and limited effective support are scientific risks to measure; do not silently change ridge, temperature, dimension or decoder after the results.",
            "The encoder was trained using same-FIT official responses. Removing a FIT query chunk from decoder memory does not turn the representation into an honest independent FIT validation.",
            "Three geometries and steps20480/16384/1280 were selected before new decoder outcomes. Heldout labels must be absent from all workers, FIT response estimation and inference.",
            "A source relocation defect was identified before freeze: loader must find exact-hash same-directory copied model.py in an independent snapshot. This is a protocol repair, not an effectiveness failure."
        ], constant_and_affine_toy_checks_read=True, toy_checks_are_engineering_only=True,
        official_FIT_gate_pending=True, fresh_saved_constant_forward_gate_pending=True,
        frozen=False, jobs_launched=False, optimizer_updates=0, new_algorithm_claimed=False,
        candidate_qualified=False, outer_or689_orofficial_reward=False)
    (ROOT / "ROOT_MATH_REVIEW_PENDING_GATES.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(dict(equations_accepted=True,source_relocation_gate_pending=True,FIT_gate_pending=True,freeze=False,jobs=False)))


if __name__ == "__main__":
    main()
