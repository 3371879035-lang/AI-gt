"""Read-only own-FIT loss geometry; no optimizer or outer target access."""
from pathlib import Path
import os
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[n]='1'
import json,hashlib,importlib.util,sys
import numpy as np,pandas as pd
import torch
torch.set_num_threads(1)
ROOT=Path(__file__).resolve().parent
TASK=ROOT.parent
MATCH=TASK/'baseline_recovery/matched_control'
RESEARCH=TASK.parent

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def module(name,p):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def cosine(a,b):return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))

def main():
    session=read(MATCH/'SESSION.json');snap=Path(session['snapshot']);bindings={}
    for name,h in session['sources'].items():
        if sha(snap/name)!=h:raise ValueError('Matched control frozen source changed')
        bindings[name]=h
    sys.path.insert(0,str(snap));worker=module('_C063_actual_worker',snap/'worker.py')
    modelmod=module('_C063_actual_model',snap/'warm_channel_coupling_adapter.py')
    dist=module('_C063_actual_member_source',snap/'distribution.py')
    runtime=module('_C063_same_FIT_runtime',session['runtime_path'])
    if sha(session['runtime_path'])!=session['runtime_sha256']:raise ValueError('Canonical runtime changed')
    canonical=read(MATCH/'CANONICAL_REPLAY_GATE.json')['records'];recipe=session['scientific_recipe'];records=[]
    for fold in ('dev0','dev1','dev2'):
        jp=MATCH/'jobs'/(fold+'_C063_seed261001_inner.json');job=read(jp);z=np.load(job['context'],allow_pickle=False)
        if sha(job['context'])!=job['context_sha256']:raise ValueError('Own-FIT packet changed')
        # Only FIT x/y/IDs/names are loaded. Neither selection_y nor any outer
        # truth/packet/metric file is read for this diagnostic.
        x,y,ids,names=z['fit_x'],z['fit_y'],z['fit_ids'],z['names'].tolist()
        art=Path(job['out']);result=read(art/'RESULT.json');curves=read(art/'CURVES.json')
        if sha(result['model_path'])!=result['model_sha256'] or sha(art/'CURVES.json')!=result['curves_sha256']:raise ValueError('Selected model/curve hash differs')
        model=modelmod.WarmChannelCoupling.load(result['model_path'])
        entry=next(c for c in canonical if c['fold']==fold and c['role']=='selection_valid')
        fitdir=RESEARCH/'overnight_20260930/data/canonical_fits'/entry['canonical_identity'][:24]
        if sha(fitdir/'models/ARTIFACT_MANIFEST.json')!=entry['manifest_sha256']:raise ValueError('Same-FIT canonical manifest differs')
        frame=pd.DataFrame(x,columns=names);frame.insert(0,'sample_id',ids)
        canonical_prediction,parts=runtime.predict_frame(frame,models=fitdir/'models',return_parts=True)
        allmembers=[];warm_member_pred=None
        for member in recipe['members']:
            if 'rebuilt_job' not in member:
                p=parts['expert_times'][[260927,260928,260931,260932,260933,260934].index(member['seed'])]
            else:
                out=MATCH/'artifacts'/(fold+'_selection_valid_'+member['rebuilt_job']);r=read(out/'RESULT.json');meta=read(r['metadata_path'])
                if meta['source_sha256']!=session['warm_source_sha256'] or not np.array_equal(meta['fit_idx'],z['fit_idx']) or meta['evaluation_labels_used'] is not False:raise ValueError('Member is not the actual same FIT')
                if sha(r['weights_path'])!=r['weights_sha256']:raise ValueError('Actual member weights differ')
                checkpoint=torch.load(r['weights_path'],map_location='cpu',weights_only=True)
                p=worker.member_prediction(checkpoint,x,names,dist)
            allmembers.append(p)
            if member['index']==6:warm_member_pred=p
        matrix=np.asarray(allmembers,float);roles=recipe['roles'];parent=.5*(.7*parts['actual_baseline_time']+.3*matrix[roles['base6']].mean(0))+.5*matrix[roles['top16']].mean(0)
        shift=read(MATCH/'assembled'/(fold+'_INNER_PARENT.json'))['calibration_shift'];parent-=shift
        parent2=np.column_stack([canonical_prediction[:,0],parent]);composition=model.predict(x,parent2)
        anchor,logwarm=model.original_state(x)
        with torch.no_grad():change=model.coupling(anchor);old=torch.exp(torch.clamp(logwarm,-25,25)).numpy();new=torch.exp(torch.clamp(logwarm+change,-25,25)).numpy()
        delta=new-old;c=model.config['member_coefficient'];unit=y[:,1].mean();truth=y[:,1]
        expected=np.clip(parent+c*delta,model.lower,model.upper)
        if not np.array_equal(expected,composition[:,1]):raise ValueError('Actual composition equation differs')
        expert_gradient=np.sign(new-truth)*new/unit;comp_gradient=c*np.sign(expected-truth)*new/unit
        comp_gradient[(parent+c*delta<=model.lower)|(parent+c*delta>=model.upper)]=0.
        records.append(dict(fold=fold,fit_rows=len(x),selected_epochs=model.epochs,
            source_context_sha256=sha(job['context']),selected_model_sha256=result['model_sha256'],
            warm_expert_physical_FIT_MAE=float(np.mean(np.abs(old-truth))),
            selected_updated_expert_physical_FIT_MAE=float(np.mean(np.abs(new-truth))),
            selected_expert_FIT_MAE_change=float(np.mean(np.abs(new-truth))-np.mean(np.abs(old-truth))),
            same_FIT_in_sample_W07_parent_physical_MAE=float(np.mean(np.abs(parent-truth))),
            selected_same_FIT_in_sample_composition_physical_MAE=float(np.mean(np.abs(composition[:,1]-truth))),
            selected_composition_FIT_MAE_change=float(np.mean(np.abs(composition[:,1]-truth))-np.mean(np.abs(parent-truth))),
            risk_derivative_wrt_log_correction=dict(expert_norm=float(np.linalg.norm(expert_gradient)),composition_norm=float(np.linalg.norm(comp_gradient)),
                cosine=cosine(expert_gradient,comp_gradient),row_sign_disagreement_fraction=float(np.mean(np.sign(new-truth)!=np.sign(expected-truth))),
                composition_gradient_coefficient=c),
            correction_scale=dict(expert_delta_mean=float(delta.mean()),expert_delta_RMS=float(np.sqrt(np.mean(delta**2))),
                composition_delta_RMS=float(np.sqrt(np.mean((composition[:,1]-parent)**2))),
                output_clip_fraction=float(np.mean((parent+c*delta<=model.lower)|(parent+c*delta>=model.upper))),
                warm_fullbatch_vs_archived_batched_prediction_max_abs_difference=float(np.max(np.abs(old-warm_member_pred)))),
            full_recorded_training_curve=[dict(epoch=r['epoch'],reported_training_expert_batch_physical_MAE=r['training_expert_physical_mae']) for r in curves],
            reported_batch_expert_MAE_is_not_post_epoch_whole_FIT_composition_MAE=True,
            own_FIT_parent_scope='In-sample prediction of19 actual own-FIT experts plus the existing own-FIT3fold rawW07-minusT2 calibration shift; not row-excludedFITOOF',
            all_teacher_models_same_FIT_source_bound=True,no_optimizer_called=True,selection_or_outer_truth_read=False))
    report=dict(status='read_only_source_bound_FIT_loss_geometry_complete',source_hashes=bindings,
        canonical_runtime_sha256=session['runtime_sha256'],optimizer_updates=0,outer_truth_read=False,selection_truth_read=False,
        scalar_coefficient=.5*.3/7+.5/16,
        actual_training_equation='mean(abs(exp(clamp(logwarm+coupling,-25,25))-FITtrueTime))/FITmeanTime',
        final_composition_equation='clip(W07parentTime + .05267857142857143*(updatedExpertTime-oldExpertTime), ownFITlower, ownFITupper)',
        gradient_equations=dict(expert='sign(updatedExpert-y)*updatedExpert/FITmeanTime',composition='c*sign(composition-y)*updatedExpert/FITmeanTime, zero at output clip'),
        interpretation='Single-expert physical LAD optimization and final-composition LAD differ in both residual signs and coefficient. Exact optimizer execution does not establish alignment with final-composition risk.',
        limitation='A full row-excludedFITW07parent was not generated by the minimalC063 control. Available in-sampleownFIT composition is diagnostic only, not independent generalization or the original OOF training diagnostic.',records=records)
    (ROOT/'C063_LOSS_DIAGNOSTIC.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print([{k:r[k] for k in ('fold','selected_epochs','warm_expert_physical_FIT_MAE','selected_updated_expert_physical_FIT_MAE','same_FIT_in_sample_W07_parent_physical_MAE','selected_same_FIT_in_sample_composition_physical_MAE','risk_derivative_wrt_log_correction','correction_scale')} for r in records])
if __name__=='__main__':main()
