"""Read the remaining MAP controls and all learned-geometry outcomes once."""
from pathlib import Path
from datetime import datetime, timezone
import json
import numpy as np
from controller import save
from review_interaction_gp_partial import digest, optimizer_summary
ROOT=Path(__file__).resolve().parent

def read(eid,fold):
    p=ROOT/'results'/f'{eid}__{fold}.json';v=json.loads(p.read_text('utf8'))
    if v['status']!='completed':raise ValueError('Incomplete evidence')
    cp=Path(v['curves_path']);c=json.loads(cp.read_text('utf8'))
    artifact=ROOT/'artifacts'/v['job_id']/'predictions.npz'
    if digest(artifact)!=v['prediction_sha256']:raise ValueError('Prediction changed')
    with np.load(artifact) as a:arr={k:a[k].copy() for k in a.files}
    wmape=np.abs(arr['pred']-arr['truth']).sum(0)/np.abs(arr['truth']).sum(0)
    if not np.allclose(wmape,[v['metrics']['wmape_iron'],v['metrics']['wmape_time']],atol=1e-14):
        raise ValueError('Recorded metric differs')
    row={k:v[k] for k in ('job_id','fold','source_hash','dataset_sha256','protocol_sha256',
        'parent_recipe_hash','metrics','parent_metrics','train_metrics','selection_metrics','selected_settings')}
    row.update(result_sha256=digest(p),curves_sha256=digest(cp),prediction_sha256=digest(artifact),
        delta=v['score_delta_vs_same_local_parent'])
    return v,c,arr,row

def contrast(a,b,aa,bb):
    for k in ('dataset_sha256','protocol_sha256','parent_recipe_hash','seed','fold'):
        if a[k]!=b[k]:raise ValueError('Unmatched comparator')
    if not np.array_equal(aa['valid_idx'],bb['valid_idx']):raise ValueError('Row scope differs')
    return dict(control=b['experiment_id'],delta=a['metrics']['score']-b['metrics']['score'],
        iron_contribution=50*(b['metrics']['wmape_iron']-a['metrics']['wmape_iron']),
        time_contribution=50*(b['metrics']['wmape_time']-a['metrics']['wmape_time']),
        mean_absolute_output_motion=np.abs(aa['pred']-bb['pred']).mean(0).tolist())

def main():
    if any((ROOT/x).exists() for x in ('REVIEW_16E.json','REVIEW_17.json')):
        raise FileExistsError('Immutable reviews already exist')
    new=[];observed=[];controls=[]
    for fold in ('dev1','dev2'):
        v,c,a,row=read('E267_DualLaplaceKernelMAP',fold);row['optimization']=optimizer_summary(c)
        row['actual_MAP']=[dict(stage=stage,target=t['target'],first=t['trace'][:2],last=t['trace'][-3:])
            for stage in ('selection','refit') for r in c[stage] for t in r['laplace_map_traces']]
        observed.append(row);new.append(v['job_id'])
        for eid in ('E266_TimeLaplaceKernelMAP','E262_UncenteredRoughControl'):
            b,_,ba,_=read(eid,fold)
            if eid.startswith('E266') and not np.array_equal(a['pred'][:,1],ba['pred'][:,1]):
                raise ValueError('Dual changed exact Time control')
            controls.append(dict(fold=fold,**contrast(v,b,a,ba)))
    save(ROOT/'REVIEW_16E.json',dict(time=datetime.now(timezone.utc).isoformat(),batch=16,
        status='COMPLETE: remaining dual folds read; earlier immutable reviews retain chronology',
        observed=observed,exact_controls=controls,findings=[
            'Remaining DualMAP loses W07 by -.219679/-.243237. Adding IronMAP to exact TimeMAP costs -.030432/-.062561. All MAP stages converge; stronger train fit is not query improvement. Retire unchanged raw-log MAP for both targets.',
            'Underlying Gaussian geometry is sometimes budget-limited; this does not invalidate the completed fixed-budget inference comparison or justify a seed/iteration rotation.'
        ],LOCAL_ONLY=True,reused_dev=True,official_scores_used=False))
    ids=('E268_WarmExpertAdditiveResidualGP','E269_WarmExpertPhysicalLAD','E270_WarmPooledGeometryControl','E271_RawTimeResidualGPControl')
    observed=[];controls=[];lookup={}
    for eid in ids:
        for fold in ('dev0','dev1','dev2'):
            v,c,a,row=read(eid,fold);new.append(v['job_id']);lookup[eid,fold]=(v,a)
            if not np.array_equal(a['pred'][:,0],a['parent'][:,0]):raise ValueError('Time-only changed Iron')
            d=a['pred'][:,1]-a['parent'][:,1]
            row['Time_correction']=dict(mean=float(d.mean()),std=float(d.std()),min=float(d.min()),max=float(d.max()))
            row['Iron_bitwise_equal']=True;row['stages']=[]
            for stage in ('selection','refit'):
                q=c[stage][-1];t=q['fit_optimizer_trace'];loss=[s['log_marginal_loss'] for s in t if 'log_marginal_loss' in s]
                row['stages'].append(dict(stage=stage,first_likelihood=loss[0],last_likelihood=loss[-1],
                    likelihood_last_evaluations=loss[-5:],optimization=t[-1],kernel_theta=q['kernel_theta'],
                    physical_residual_center=q['physical_residual_center'],physical_residual_scale=q['physical_residual_scale'],
                    expert_group_sizes=q['expert_group_sizes'],map_first=q['map_trace'][:2],map_last=q['map_trace'][-3:]))
            observed.append(row)
    for fold in ('dev0','dev1','dev2'):
        for eid,control in ((ids[0],ids[2]),(ids[1],ids[0]),(ids[2],ids[3])):
            v,a=lookup[eid,fold];b,ba=lookup[control,fold]
            controls.append(dict(fold=fold,experiment=eid,**contrast(v,b,a,ba)))
    save(ROOT/'REVIEW_17.json',dict(time=datetime.now(timezone.utc).isoformat(),batch=17,status='COMPLETE:12 of12',
        observed=observed,exact_controls=controls,findings=[
            'Every arm has tiny positive W07 deltas in dev0/dev1 but a larger negative dev2. No robust W07 gain. Warm sum -.001516 average; physical LAD -.001735; pooled -.001544; raw -.001714.',
            'Learned feature geometry does not establish advantage over raw control. Kernel length is near .1 and high-dimensional groups have177-417 channels. dev0/dev2 train97.80-98.10 versus query96.24-96.31; dev1 geometry often suppresses amplitude/noise explains most residual. These are transfer/fit-gap evidence, not proof that all residual signals are absent.',
            'Warm physical LAD uses exactly the Gaussian covariance and improves same-arm query onlydev0; MAP dev1 inner fit reaches200 without primal convergence. Other five warmMAP stages converge. Do not hide the nonconvergence or rotate this failed recipe.',
            'Trace annotation defect: reused latent_laplace_map labels objective_units as standardized log-target. This batch passed standardized physical Time OOF residuals, verified in frozen expert_residual_gp source/config. Metadata wording is invalid, numerical objective/iterations/predictions are retained. No frozen source or curve is rewritten; new work must state correct units.',
            'Next change: learn input-dependent observation scale jointly with median via distributional boosting and a natural-gradient metric. This replaces fixed/global noise and local covariance geometry with supervised CART conditional regions; same-source Euclidean-gradient and fixed-scale controls isolate mechanisms. Inner selection chooses physical median MAE only. Not a GP length/depth/seed sweep.'
        ],limitations=dict(LOCAL_ONLY=True,reused_dev=True,official_scores_used=False,no_untouched_confirm=True),
        metadata_correction_does_not_prove_or_disprove_organizer_acceptance=True))
    ledger=json.loads((ROOT/'reviewed_jobs.json').read_text('utf8'))
    for jid in new:
        if jid not in ledger:ledger.append(jid)
    save(ROOT/'reviewed_jobs.json',ledger)
    print(json.dumps(dict(reviewed=len(ledger),new=len(new),exact_controls=controls)))

if __name__=='__main__':main()
