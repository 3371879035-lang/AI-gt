"""Read-only known-label OOF diagnostics. Does not read test data or scores."""
import os
for _v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[_v] = "1"
import hashlib
import json
from pathlib import Path
import numpy as np

SOURCE = Path(r"D:\AI+钢铁1\research\stack3_A.npz")
OUTPUT = Path(__file__).parent / "AGGREGATE_DIAGNOSIS.json"

def summaries(x):
    x = np.asarray(x, float)
    return dict(mean=float(x.mean()), minimum=float(x.min()), maximum=float(x.max()),
                quantiles={str(q): float(np.quantile(x, q)) for q in [.01,.05,.1,.25,.5,.75,.9,.95,.99]})

def metric(pred, y, parent):
    mae = float(np.mean(np.abs(pred-y)))
    parent_mae = float(np.mean(np.abs(parent-y)))
    return dict(MAE_seconds=mae, dMAE_seconds=mae-parent_mae,
                WMAPE=float(np.sum(np.abs(pred-y))/np.sum(np.abs(y))),
                mean_signed_error_seconds=float(np.mean(pred-y)))

def diversity(matrix):
    centered=matrix-matrix.mean(axis=0,keepdims=True)
    covariance=centered.T@centered/(len(centered)-1)
    spectrum=np.maximum(np.linalg.eigvalsh(covariance),0)
    positive=spectrum[spectrum>spectrum.max()*1e-12]
    p=positive/positive.sum()
    corr=np.corrcoef(matrix,rowvar=False)
    off=corr[np.triu_indices_from(corr,k=1)]
    return dict(pairwise_correlation=summaries(off),
                participation_effective_rank=float(positive.sum()**2/np.sum(positive**2)),
                entropy_effective_rank=float(np.exp(-np.sum(p*np.log(p)))),
                rank_at_relative_eigenvalue_1e_12=int(len(positive)),
                first_eigenvalue_share=float(spectrum[-1]/spectrum.sum()))

def brackets(matrix, y, parent):
    residual=matrix-y[:,None]
    low=matrix.min(axis=1); high=matrix.max(axis=1)
    q05,q95=np.quantile(matrix,[.05,.95],axis=1)
    all_high=np.all(residual>0,axis=1); all_low=np.all(residual<0,axis=1)
    outside_low=y<low; outside_high=y>high
    return dict(
        all_predictions_high_count=int(all_high.sum()), all_predictions_low_count=int(all_low.sum()),
        mixed_or_exact_count=int((~all_high&~all_low).sum()),
        minmax_coverage_count=int(((y>=low)&(y<=high)).sum()),
        minmax_coverage=float(np.mean((y>=low)&(y<=high))),
        minmax_width_seconds=summaries(high-low),
        q05_q95_coverage=float(np.mean((y>=q05)&(y<=q95))),
        q05_q95_width_seconds=summaries(q95-q05),
        signed_bias_by_model_seconds=summaries(residual.mean(axis=0)),
        oracle_interval_projection_lower_bound_MAE_seconds=float(np.mean(np.maximum(low-y,0)+np.maximum(y-high,0))),
        oracle_best_member_per_row_MAE_seconds=float(np.mean(np.min(np.abs(residual),axis=1))),
        oracle_note="Uses each known true label to choose the closest member or interval point; unavailable at deployment and not a candidate/reward.",
        aggregation_diagnostics={
            "parent_T2":metric(parent,y,parent),
            "minmax_midpoint":metric((low+high)/2,y,parent),
            "model_median":metric(np.median(matrix,axis=1),y,parent),
            "uniform_mean":metric(np.mean(matrix,axis=1),y,parent),
            "quantile_interval_midpoint":metric((q05+q95)/2,y,parent)},
        parent_absolute_error_deciles=[dict(
            quantile_lower=i/10,quantile_upper=(i+1)/10,
            rows=int(mask.sum()),
            all_same_direction_fraction=float(np.mean((all_high|all_low)[mask])),
            minmax_coverage=float(np.mean((~outside_low&~outside_high)[mask])),
            parent_MAE_seconds=float(np.mean(np.abs(parent-y)[mask]))
            ) for i in range(10) for mask in [
                (np.argsort(np.argsort(np.abs(parent-y),kind="stable"),kind="stable")>=len(y)*i/10)&
                (np.argsort(np.argsort(np.abs(parent-y),kind="stable"),kind="stable")<len(y)*(i+1)/10)
            ]])

def family(name):
    if name.startswith("d26"): return "d26_name_group"
    if name.startswith("d32"): return "d32_name_group"
    if name.startswith("c8_"): return "c8_name_group"
    if name.startswith("v18_"): return "v18_name_group"
    if name.startswith("kit_"): return "kit_name_group"
    if name.startswith("t") and name[1:].isdigit(): return "t_name_group"
    if name.startswith("r") and name[1:].isdigit(): return "r_name_group"
    if name.startswith("m"): return "m_name_group"
    return "other_name_group"

def main():
    with np.load(SOURCE,allow_pickle=False) as p:
        A=p['A']; y=p['yb']; parent=p['T2']; names=p['names'].tolist()
    assert np.isfinite(A).all() and np.isfinite(y).all() and np.isfinite(parent).all()
    residual=A-y[:,None]
    groupnames=sorted(set(map(family,names)))
    familymean=np.column_stack([A[:,[i for i,n in enumerate(names) if family(n)==g]].mean(axis=1) for g in groupnames])
    covariance=np.cov(residual,rowvar=False)
    common=residual.mean(axis=1)
    report=dict(
        source=str(SOURCE),source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        rows=len(y),models=A.shape[1],source_verified_prior_root_rebuild_exact=True,
        scope="Known-label development OOF only; no test prediction or official score read. Diagnostic, not independent confirmation or candidate selection.",
        caveats=["2065 repeatedly reused development rows from 2754 official training rows; original 689 holdout not opened here.",
                 "187 columns contain many correlated seeds/checkpoints, not 187 independent mechanisms.",
                 "No metaweights fitted or predictions exported. Mean/median/midpoint evaluated solely as diagnostics.",
                 "Name-prefix groups are descriptive, not verified mechanism families.",
                 "Empirical OOF minmax coverage is not calibrated coverage or a guarantee for hidden test rows.",
                 "Residual correlation/eigenvalue concentration includes the shared true-target term; it diagnoses common observed errors, not irreducible noise or architectural identity."],
        exact_unique_prediction_columns=len({hashlib.sha256(A[:,j].tobytes()).hexdigest() for j in range(A.shape[1])}),
        truth_summary_seconds=summaries(y),
        residual_diversity=diversity(residual),
        prediction_diversity=diversity(A),
        centered_prediction_offsets_from_T2_diversity=diversity(A-parent[:,None]),
        mean_common_residual_variance_share=float(A.shape[1]*np.var(common,ddof=1)/np.trace(covariance)),
        all_models=brackets(A,y,parent),
        grouping={g:int(sum(family(n)==g for n in names)) for g in groupnames},
        name_group_mean_representatives=brackets(familymean,y,parent),
        familymean_residual_diversity=diversity(familymean-y[:,None]),
        folds=[dict(fold=f"dev{i}",rows=int(stop-start),diagnostics=brackets(A[start:stop],y[start:stop],parent[start:stop]))
               for i,(start,stop) in enumerate([(0,689),(689,1377),(1377,2065)])],
        fold_order_note="Contiguous dev0/dev1/dev2 sizes follow prior audited matrix construction; verify against saved assembly if treating fold-specific figures as primary.")
    OUTPUT.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"report":str(OUTPUT),"rows":len(y),"models":A.shape[1],
                      "all_model_bracket_coverage":report['all_models']['minmax_coverage'],
                      "residual_correlation_median":report['residual_diversity']['pairwise_correlation']['quantiles']['0.5']},ensure_ascii=False,indent=2))

if __name__=="__main__": main()
