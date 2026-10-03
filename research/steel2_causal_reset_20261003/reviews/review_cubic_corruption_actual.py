"""Root checks complete recorded pilots; zero extra fits and no outer labels."""
from pathlib import Path
import os,sys,importlib.util,json,math
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'reviews'))
from runner import read,put,sha,now
from close_open_frontiers import save
import psutil

def load(p,name):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def cubic():
    s=ROOT/'model_dream/after_symbolic_topology_feedback';e=s/'actual_engineering'
    gate=read(ROOT/'reviews/CUBIC_EDGE_FUNCTION_SOURCE_ROOT_REVIEW.json')
    assert all(sha(s/n)==h for n,h in gate['source_files'].items())
    c=read(e/'COMPACT.json');assert c['status']=='ENGINEERING_COMPLETE'
    curves={};reports={};arms={};updates=0
    for arm,v in c['results'].items():
        summary=v['summary'];p=e/'PRIVATE'/arm
        assert v['exit_code']==0 and all(summary[k] for k in ('same_cold_exact','fresh_cold_exact','learned_same_fresh_exact','iron_unchanged'))
        assert summary['minimum_available_gib']>=5 and not summary['outer_scored']
        manifest=read(p/'MANIFEST.json');assert all(sha(p/n)==h for n,h in manifest.items())
        q=curves[arm]=read(p/'CURVES.json');r=reports[arm]=read(p/'REPORT.json');sel=q['selection']
        assert len(sel)==122 and len(q['refit'])==1 and summary['selected_epoch']==0
        assert min(z['selection_time_mae_min'] for z in sel)==summary['parent_inner_mae_min']
        assert all(math.isfinite(v) for z in sel for v in z.values() if isinstance(v,(int,float)))
        assert all(z['fit_floor_count']==0 for z in sel[1:])
        d=r['selection_diagnostics'];g=d['first_edge_gradient_norms'];assert len(g)==120
        if arm=='zero_edges':assert max(g)==0 and r['learned_first_spline_norm']==0
        else:assert min(g)>0 and r['learned_first_spline_norm']>0
        assert sel[-1]['first_base_delta']>0 and sel[-1]['last_coef_delta']>0
        updates+=summary['total_optimizer_updates']
        student=min(sel[1:],key=lambda z:z['selection_time_mae_min'])
        arms[arm]=dict(selected_epoch=0,parent_inner_min=summary['parent_inner_mae_min'],best_student_inner_min=student['selection_time_mae_min'],best_student_epoch=student['epoch'],last_fit_min=sel[-1]['fit_time_mae_min'],last_inner_min=sel[-1]['selection_time_mae_min'],initial_cold_fit_min=sel[1]['fit_time_mae_min'],last_first_edge_L2=sel[-1]['first_spline_coef_delta'],gradient_min=min(g),gradient_max=max(g),trainable_params=d['total_trainable_params'],last20_best_inner_min=min(z['selection_time_mae_min'] for z in sel[-20:]),curve_sha256=sha(p/'CURVES.json'),actual_updates=summary['total_optimizer_updates'],same_selected_and_terminal_fresh_cold=True)
    assert curves['zero_edges']['selection'][1]==curves['learned_edges']['selection'][1]
    assert updates==240
    # Remaining engineering diagnostics: trusted own saved models, fit-only
    # target normalizers; no optimizer, refitting, or outer-target decoding.
    ram=psutil.virtual_memory().available/2**30
    if ram<5.9:raise RuntimeError('DEFERRED_POSTFIT_DIAGNOSTIC_RAM')
    import numpy as np
    m=load(s/'main.py','_root_postfit_cubic');t=m.torch
    with np.load(ROOT/'data/dataset.npz',allow_pickle=False) as z:x=z['X'].astype(float);names=z['names'].tolist()
    with np.load(ROOT/'data/parents_w07/dev0/predictions.npz',allow_pickle=False) as z:
        idx={n:z[n].astype(int) for n in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')}
    a,b,tr,va=[idx[n] for n in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')]
    decoder=load(ROOT/'service_objective/teacher_adapter.py','_root_postfit_selective')
    y=decoder.selective_targets(ROOT/'data/dataset.npz',len(x),tr.tolist());assert np.isnan(y[va]).all()
    domains={}
    for arm in arms:
        p=e/'PRIVATE'/arm;model=m.Model.load(p/'learned_model.pkl');refit=m.Model.load(p/'model.pkl')
        center=float(np.median(y[tr,1]));scale=max(float(np.median(np.abs(y[tr,1]-center))),1e-6)
        assert refit.center==center and refit.scale==scale and refit.net is None
        domains[arm]={}
        for tag,rows in [('selection_fit',a),('selection_inner',b),('outer_X_only',va)]:
            z=t.from_numpy(model.prep.transform(x[rows]))
            with t.no_grad():
                h=t.tanh(model.net.first(z)/np.sqrt(z.shape[1]));raw=model.raw_time(x[rows]);bs=m.basis(z,model.net.first.knots);bh=m.basis(h,model.net.last.knots)
            assert np.isfinite(raw).all()
            domains[arm][tag]=dict(rows=len(rows),raw_min=float(raw.min()),raw_max=float(raw.max()),floor_count=int((raw<1e-6).sum()),first_partition_max_error=float((bs.sum(-1)-1).abs().max()),last_partition_max_error=float((bh.sum(-1)-1).abs().max()),hidden_abs_over_point99_fraction=float((h.abs()>.99).double().mean()))
    put(ROOT/'reviews/CUBIC_EDGE_POSTFIT_DOMAIN_DIAGNOSTIC.json',dict(time=now(),fit_calls=0,optimizer_updates=0,outer_labels_decoded=False,domains=domains,ownfit_normalizers_independently_verified=True))
    put(ROOT/'reviews/CUBIC_EDGE_COMPLETE_COMPACT_CURVES.json',{arm:dict(selection=[{k:v for k,v in z.items() if k in ('epoch','fit_time_mae_min','selection_time_mae_min','first_spline_coef_delta','first_spline_contribution_RMS','fit_floor_count')} for z in q['selection']],refit=q['refit']) for arm,q in curves.items()})
    return save('CUBIC_EDGE_FUNCTION_ROOT_ENGINEERING_RESULT_REVIEW.json','MODEL_CUBIC_EDGE_INTERNAL_PAIR','MODEL_DREAM_CUBIC_EDGE_FUNCTION',arms,
        'Both arms actually execute120 updates from an identical cold22.475min function. Learned first spline gives6.011min best internal student versus frozen8.174min; still weaker than4.990min matching W07 and selectsparent0. Active spline gradient/motion and zero fit floors verified; selected origin and full121 learned models separately replay. Both trajectories still improve near the fixed pilot limit: convergence and adequacy of120 updates are NOT established. Do not declare all KAN failed or silently append a seed/clock sweep. Send complete curves and newly found cloud composed-KAN history to the independent model for a causal depth/allocation decision. No candidate or outer gain.',
        dict(source_sha256=sha(s/'main.py'),helper_sha256=sha(e/'run.py'),compact_sha256=sha(e/'COMPACT.json'),postfit_domains_sha256=sha(ROOT/'reviews/CUBIC_EDGE_POSTFIT_DOMAIN_DIAGNOSTIC.json')),actual_fits=4,actual_optimizer_updates=240,additional_diagnostic_fits=0,convergence_established=False)

def corruption():
    s=ROOT/'model_dream/after_hinge_broader_search';e=s/'actual_engineering';c=read(e/'COMPACT/PAIRED.json')
    gate=read(ROOT/'reviews/CORRUPTION_ORIGIN_SOURCE_ROOT_REVIEW.json')
    assert all(sha(s/n)==h for n,h in gate['source_files'].items())
    assert all(sha(e/n)==h for n,h in gate['actual_engineering_source_files'].items())
    assert c['actual_fits']==4 and c['actual_total_epochs']==623 and not c['outer_scored']
    arms={};phases={};compact_curves={}
    for arm,v in c['arms'].items():
        p=e/'REPORTS'/arm;r=read(p/'REPORT.json');assert sha(p/'REPORT.json')==v['report_sha256']
        assert all(r[k] for k in ('source_before_after_equal','same_process_bitwise','fresh_process_bitwise','Iron_bitwise'))
        assert not r['outer_targets_decoded'] and not r['outer_scored'] and r['min_available_gib']>=5
        selected=r['selected_settings']['epochs'];q=r['selection_curves'];f=r['refit_curves']
        assert selected in (105,118) and len(f)==selected+1 and len(q)==121
        assert abs(min(z['selection_time_mae_min'] for z in q)-r['selected_inner_min'])<1e-12
        assert all(all(v['checks'].values()) for v in r['fit_states'].values())
        assert all(d['clamp_fraction']==0 for d in r['actual_domains'].values())
        for phase,checks in r['actual_target_free_FD'].items():
            assert all(z['error']<=z['tolerance'] for z in checks.values())
            assert checks['fixed_pretext']['mask_only_encoder_gradient_norm']>0
        phases[arm]={};compact_curves[arm]=dict(selection=q,refit=f,pretraining={})
        for phase in ('selection','refit'):
            rec=read(p/(phase+'_curves.json'));pre=rec['pretraining_curves'];assert len(pre)==40
            for z in pre:
                assert z['actual_mask_prevalence']==z['supervision_mask_prevalence'] and z['donors_within_fit']
                assert z['query_rows_used']==0 and not z['targets_used'] and z['encoder_gradient_norm_max']>0
            phases[arm][phase]=rec
            compact_curves[arm]['pretraining'][phase]=[{k:v for k,v in z.items() if k in ('epoch','mask_BCE','reconstruction','actual_mask_detection_accuracy','mask_alignment_fraction','encoder_gradient_norm_max')} for z in pre]
        pr=phases[arm]['selection']['pretraining_curves'];base_acc=sum(max(p,1-p) for p in pr[-1]['actual_mask_prevalence'])/22
        arms[arm]=dict(selected_epoch=selected,parent_inner_min=r['selection_W07_inner_min'],selected_inner_min=r['selected_inner_min'],selection_last_fit_min=q[-1]['fit_time_mae_min'],selection_last_inner_min=q[-1]['selection_time_mae_min'],refit_final_fit_min=f[-1]['fit_time_mae_min'],pretext_initial_reconstruction=pr[0]['reconstruction'],pretext_final_reconstruction=pr[-1]['reconstruction'],pretext_final_accuracy=pr[-1]['actual_mask_detection_accuracy'],field_majority_accuracy=base_acc,pretext_accuracy_above_majority=pr[-1]['actual_mask_detection_accuracy']-base_acc,report_sha256=sha(p/'REPORT.json'),actual_epochs=r['actual_total_epochs'],same_fresh_cold=True)
    for phase in ('selection','refit'):
        a,b=phases['aligned'][phase],phases['shuffled'][phase]
        assert a['initial_hash']==b['initial_hash'] and a['pretrain_hash']!=b['pretrain_hash']
        assert all(x['corrupted_sha256']==y['corrupted_sha256'] for x,y in zip(a['pretraining_curves'],b['pretraining_curves']))
        assert all(x['mask_alignment_fraction']==1 for x in a['pretraining_curves'])
        assert all(y['mask_alignment_fraction']<1 for y in b['pretraining_curves'])
    put(ROOT/'reviews/CORRUPTION_ORIGIN_COMPLETE_COMPACT_CURVES.json',compact_curves)
    return save('CORRUPTION_ORIGIN_ROOT_ENGINEERING_RESULT_REVIEW.json','MODEL_CORRUPTION_ORIGIN_INTERNAL_PAIR','MODEL_DREAM_CORRUPTION_ORIGIN',arms,
        'Four realfit phases execute623 pretrain/fineepochs. Reconstruction and detector gradients are active, identical corruption/init and shuffled marginalcontrol verified, but aligned internal6.90082min is slightly worse than shuffled6.88640min and both weak againstW074.98994. Actual detection accuracy is close to field-majority; it does not establish informative representation or a reliable alignment gain. Ownfit scales/prep and4FD probes plus ownrefit fresh replay pass; no outer reward. Stop this fixed alignedpretext pilot, not all selfsupervision. Selected epochs105/118 and still improving fit do not prove global convergence. Consider separate source-level supervision/origin decision from complete feedback and cloud maskedTransformer coverage.',
        dict(source_sha256=sha(s/'corruption_origin.py'),compact_sha256=sha(e/'COMPACT/PAIRED.json')),actual_fits=4,actual_epochs=623,convergence_established=False,full_VIME_reproduction=False)

if __name__=='__main__':print(json.dumps([cubic(),corruption()],ensure_ascii=False))
