"""Read-only fixed-rate objective and legal fit-innovation diagnosis."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
import sys
import time
import numpy as np
import torch

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent.parent
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text('utf-8-sig'))
def corr(a,b):return float(np.corrcoef(a,b)[0,1])
def summary(a):return dict(mean=float(np.mean(a)),std=float(np.std(a)),MAE=float(np.abs(a).mean()),
    median=float(np.median(a)),p10=float(np.quantile(a,.1)),p90=float(np.quantile(a,.9)))

def main():
    tick=time.monotonic();torch.set_num_threads(1);folds=[]
    with np.load(ROOT/'data/dataset.npz',allow_pickle=False) as data:
        x,y,names=data['X'].astype(float),data['y'].astype(float),data['names'].tolist()
    for fold in ('dev0','dev1'):
        job=read(ROOT/'jobs'/('RATE_E1_ClampedRateJoint_'+fold+'.json'))
        result=read(ROOT/'results'/('RATE_E1_ClampedRateJoint_'+fold+'.json'))
        directory=Path(job['source_directory']);sys.path.insert(0,str(directory))
        for name,digest in job['source_files'].items():assert sha(directory/name)==digest
        spec=importlib.util.spec_from_file_location('_b07_frozen',directory/'rate_solved_first.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        assert sha(result['model_path'])==result['model_sha256']
        final=module.RateSolvedModel.load(result['model_path'])
        manifest=read(ROOT/'data/warm_experts'/fold/'manifest.json')
        ids=np.asarray(manifest['refit']['fit_idx']);q=x[ids];truth=y[ids]
        with np.load(ROOT/'data/parents_w07'/fold/'predictions.npz',allow_pickle=False) as data:
            assert np.array_equal(ids,data['train_idx']);parent=data['train_oof'].copy()
        means=truth.mean(0);rate=final.rate_prediction(q)
        anchor=module.warm.FullFunctionModel(final.body.config,final.body.names,final.body.seed,
            final.body.checkpoints,final.body.sources,final.body.coefficients,final.body.provenance,
            final.body.raw_center,final.body.raw_scale,final.body.levels,final.body.rate_center)
        initial_time=anchor.predict(q,parent)[:,1];final_time=final.predict(q,parent)[:,1]
        pseudo=truth[:,0]/rate;aux_weight=rate*means[1]/means[0]
        time_error=initial_time-truth[:,1];pseudo_error=pseudo-truth[:,1]
        residual=truth-parent
        grad_t=np.sign(initial_time-truth[:,1])/means[1]
        grad_i=np.sign(initial_time-pseudo)*rate/means[0]
        # Exact per-row minimizer of primary L1 plus fixed product L1.
        unconstrained_row_minimum=np.where(aux_weight>1,pseudo,truth[:,1])
        loss_direct=np.abs(initial_time*rate-truth[:,0])/means[0]
        loss_equivalent=aux_weight*np.abs(initial_time-pseudo)/means[1]
        assert np.allclose(loss_direct,loss_equivalent,rtol=1e-12,atol=1e-12)
        group=[]
        spout=q[:,names.index('spout_no')]
        for s in np.unique(spout):
            m=spout==s
            if m.sum()>=8:group.append(dict(spout=float(s),fit_rows=int(m.sum()),
                pseudo_error=summary(pseudo_error[m]),parent_residual_correlation=corr(residual[m,0],residual[m,1]),
                scalar_gradient_opposition_fraction=float(np.mean(grad_t[m]*grad_i[m]<0))))
        folds.append(dict(fold=fold,source_hash=job['source_hash'],source_files=job['source_files'],
            result_sha256=sha(ROOT/'results'/('RATE_E1_ClampedRateJoint_'+fold+'.json')),
            model_sha256=result['model_sha256'],fit_rows=len(ids),fit_idx_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
            selected_Time_epoch=result['selected_settings']['epochs'],selected_rate_epoch=result['selected_settings']['rate_epochs'],
            initial_Time_error=summary(time_error),final_Time_error=summary(final_time-truth[:,1]),
            fixed_rate_pseudo_Time_error=summary(pseudo_error),fixed_rate_product_weight=summary(aux_weight),
            auxiliary_weight_exceeds_primary_fraction=float(np.mean(aux_weight>1)),
            unconstrained_row_loss_minimum_error=summary(unconstrained_row_minimum-truth[:,1]),
            scalar_Time_product_derivative_opposition_fraction=float(np.mean(grad_t*grad_i<0)),
            pseudo_error_initial_Time_error_correlation=corr(pseudo_error,time_error),
            parent_fit_OOF_innovation_correlation=corr(residual[:,0],residual[:,1]),
            parent_Iron_innovation_initial_Time_error_correlation=corr(residual[:,0],time_error),
            parent_Iron_innovation=summary(residual[:,0]),parent_Time_innovation=summary(residual[:,1]),
            parent_innovation_sign_agreement=float(np.mean(np.sign(residual[:,0])==np.sign(residual[:,1]))),
            algebra_equivalence_max_abs_error=float(np.max(abs(loss_direct-loss_equivalent))),spout_groups=group))
    report=dict(time=datetime.now(timezone.utc).isoformat(),seconds=time.monotonic()-tick,folds=folds,
        evidence_path=str(ROOT/'reviews/B07_RATE_EVIDENCE.json'),evidence_sha256=sha(ROOT/'reviews/B07_RATE_EVIDENCE.json'),
        no_query_targets_used=True,no_optimizer_or_fitting=True,torch_threads=1,
        interpretation='For fixed positive rate, equal normalized primary/product L1 is per-row supervision toward trueTime and pseudoTime=Iron/rate with weight rate*meanTime/meanIron. If weight>1, the unconstrained row optimum is pseudoTime. Parameter sharing constrains those individual optima. Fit-only OOF cross-target innovations are exploratory diagnostic evidence, not causal or external generalization proof.')
    (HERE/'FIT_ONLY_DIAGNOSTICS.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n','utf-8')
    print(json.dumps(dict(seconds=report['seconds'],folds=[{k:r[k] for k in ('fold','fit_rows','fixed_rate_pseudo_Time_error',
        'initial_Time_error','auxiliary_weight_exceeds_primary_fraction','scalar_Time_product_derivative_opposition_fraction',
        'parent_fit_OOF_innovation_correlation','parent_Iron_innovation_initial_Time_error_correlation')} for r in folds])))

if __name__=='__main__':main()
