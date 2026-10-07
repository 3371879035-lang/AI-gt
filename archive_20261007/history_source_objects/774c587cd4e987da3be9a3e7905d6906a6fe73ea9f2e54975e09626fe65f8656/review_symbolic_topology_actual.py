"""Root post-fit review; no targets decoded, no optimization or new fits."""
import os,sys,importlib.util,collections,math
from pathlib import Path
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from runner import read,put,sha,now
import psutil
from close_open_frontiers import save
S=ROOT/'model_dream/after_privileged_distillation_feedback';E=S/'actual_engineering'
g=read(ROOT/'reviews/SYMBOLIC_TOPOLOGY_SOURCE_ROOT_REVIEW.json')
assert all(sha(S/n)==h for n,h in g['source_files'].items())
assert psutil.virtual_memory().available/2**30>=5.9
import numpy as np
spec=importlib.util.spec_from_file_location('_reviewed_symbolic',S/'main.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
C=read(E/'COMPACT.json');assert C['status']=='ENGINEERING_COMPLETE' and not C['outer_scored'] and not C['pending']
with np.load(ROOT/'data/dataset.npz',allow_pickle=False) as z:X=z['X'].astype(float);names=z['names'].tolist()
with np.load(ROOT/'data/parents_w07/dev0/predictions.npz',allow_pickle=False) as z:
    a=z['selection_train_idx'].astype(int);tr=z['train_idx'].astype(int);pa=z['selection_train_oof'].copy();pt=z['train_oof'].copy()
arms={};curve_summaries={};curves={};diagnostics={};total=0
for arm,v in C['results'].items():
    assert v['exit_code']==0;s=v['summary'];p=E/'PRIVATE'/arm
    assert all(sha(p/n)==h for n,h in read(p/'MANIFEST.json').items())
    assert all(s[k] for k in ('same_cold_exact','fresh_cold_exact','exact_parent_epoch0','iron_unchanged','learned_same_fresh_exact'))
    assert not s['outer_scored'] and not s['outer_labels_decoded'] and s['minimum_available_gib']>=5
    q=read(p/'CURVES.json');r=read(p/'REPORT.json');curves[arm]=q
    assert len(q['selection'])==25 and s['selected_epoch']==0 and len(q['refit'])==1
    assert min(z['selection_time_mae_min'] for z in q['selection'])==s['parent_inner_mae_min']==s['selected_inner_mae_min']
    stage_summary={};ops=collections.Counter();pop=[]
    for stage,rows in (('selection',a),('refit',tr)):
        d=r[stage+'_diagnostics'];trace=d['supervised_lineage_trace']
        assert d['fit_rows']==len(rows) and not d['query_labels_in_graph'] and not d['parent_Time_in_training']
        assert d['fit_only_topology'] and d['Iron_serving_unchanged'] and d['student_inputs_raw_X_only']
        assert d['candidate_fits']==16*len(trace) and d['irls_solves']==12*d['candidate_fits']
        for generation in trace:
            assert len(generation['candidate_lineage'])==16
            pop.append(generation['population_hash'])
            for child in generation['candidate_lineage']:
                assert math.isfinite(child['fit_MAE_min']) and child['fit_MAE_min']>=0 and 4<=child['nodes']<=60
                ops[child['operator']]+=1
                if arm=='evolution' and generation['epoch']>1:assert child['parent_hash'] and child['donor_hash']
        stage_summary[stage]=dict(fit_rows=d['fit_rows'],candidate_fits=d['candidate_fits'],IRLS_updates=d['irls_solves'],initial_ridge_solves=d['candidate_fits'])
        total+=d['candidate_fits']
    curve_summaries[arm]=[dict(epoch=z['epoch'],fit_min=z['fit_time_mae_min'],inner_min=z.get('selection_time_mae_min'),nodes=z.get('winner_nodes'),candidate_fits=z.get('candidate_fits',0),smooth_start=z.get('smooth_objective_start'),smooth_end=z.get('smooth_objective_end')) for z in q['selection']]
    for z in q['selection'][1:]:
        assert z['candidate_fits']==16*z['epoch']
        assert math.isfinite(z['smooth_objective_start']) and math.isfinite(z['smooth_objective_end']) and z['smooth_objective_end']<=z['smooth_objective_start']+1e-8
    assert all(q['selection'][i]['fit_time_mae_min']<=q['selection'][i-1]['fit_time_mae_min']+1e-10 for i in range(2,25))
    learned=m.Model.load(p/'learned_model.pkl');selected=m.Model.load(p/'model.pkl')
    assert learned.candidate is not None and selected.candidate is None
    assert selected.prep.state()==m.Prep(X[tr],names).state() and learned.prep.state()==m.Prep(X[a],names).state()
    domains={}
    for domain,model,x,parent,expected in (
        ('learned_selection_fit',learned,X[a],pa,None),
        ('selected_refit_fit',selected,X[tr],pt,None)):
        out=model.predict(x,parent);assert np.isfinite(out).all() and (out>0).all() and np.array_equal(out[:,0],parent[:,0])
        if model.candidate is None:domains[domain]=dict(rows=len(x),selected_anchor=True,served_finite_positive=True,Iron_unchanged=True);continue
        design,_=m.design(model.prep.transform(x),model.candidate['genes'],model.candidate['stats']);raw=model.center+model.scale*(design@np.asarray(model.candidate['coef']))
        assert np.isfinite(raw).all()
        domains[domain]=dict(rows=len(x),pre_floor_min=float(raw.min()),pre_floor_max=float(raw.max()),floor_count=int((raw<1e-6).sum()),served_finite_positive=True,Iron_unchanged=True)
    for domain,model,input_name,fresh_name in (
        ('learned_selection_inner',learned,'LEARNED_COLD_INPUT.npz','LEARNED_FRESH.npy'),
        ('selected_outer_X',selected,'COLD_INPUT.npz','FRESH.npy')):
        with np.load(p/input_name,allow_pickle=False) as z:assert set(z.files)=={'X','parent'};x=z['X'];parent=z['parent']
        out=model.predict(x,parent);fresh=np.load(p/fresh_name,allow_pickle=False)
        assert np.array_equal(out,fresh) and np.isfinite(out).all() and (out>0).all() and np.array_equal(out[:,0],parent[:,0])
        if model.candidate is None:
            assert np.array_equal(out,parent) and np.array_equal(out,np.load(p/'EXPECTED.npy',allow_pickle=False))
            domains[domain]=dict(rows=len(x),selected_anchor=True,actual_same_fresh_bitwise=True,served_finite_positive=True,Iron_unchanged=True)
        else:
            design,_=m.design(model.prep.transform(x),model.candidate['genes'],model.candidate['stats']);raw=model.center+model.scale*(design@np.asarray(model.candidate['coef']))
            assert np.isfinite(raw).all()
            domains[domain]=dict(rows=len(x),pre_floor_min=float(raw.min()),pre_floor_max=float(raw.max()),floor_count=int((raw<1e-6).sum()),actual_same_fresh_bitwise=True,served_finite_positive=True,Iron_unchanged=True)
    diagnostics[arm]=domains
    nonzero=q['selection'][1:];best=min(nonzero,key=lambda z:z['selection_time_mae_min'])
    arms[arm]=dict(selected_epoch=0,parent_inner_min=s['parent_inner_mae_min'],best_learned_inner_min=best['selection_time_mae_min'],best_learned_epoch=best['epoch'],final_fit_min=nonzero[-1]['fit_time_mae_min'],final_inner_min=nonzero[-1]['selection_time_mae_min'],learned_winner_nodes=nonzero[-1]['winner_nodes'],actual_candidate_fits=s['total_candidate_fits'],actual_IRLS_updates=s['total_IRLS_solves'],initial_ridge_solves=s['total_candidate_fits'],lineage_operator_counts=dict(ops),distinct_populations=len(set(pop)),stages=stage_summary,ownrefit_selected_anchor=True,same_fresh_learned_and_selected=True,report_sha256=sha(p/'REPORT.json'),curves_sha256=sha(p/'CURVES.json'))
assert total==768
assert curves['random_search']['selection'][1]==curves['evolution']['selection'][1]
assert read(E/'PRIVATE/random_search/REPORT.json')['selection_diagnostics']['supervised_lineage_trace'][0]==read(E/'PRIVATE/evolution/REPORT.json')['selection_diagnostics']['supervised_lineage_trace'][0]
put(ROOT/'reviews/SYMBOLIC_TOPOLOGY_POSTFIT_DOMAINS.json',dict(time=now(),scope='X_only_no_new_fits_no_targets_decoded',domains=diagnostics,new_fits=0,new_label_evaluations=0,internal_AST_clip_incidence_not_measured=True))
put(ROOT/'reviews/SYMBOLIC_TOPOLOGY_COMPACT_CURVES.json',dict(time=now(),scope='Existing_internal_selection_curves_no_coefficients_or_row_predictions',curves=curve_summaries))
assert all(sha(S/n)==h for n,h in g['source_files'].items())
print(save('SYMBOLIC_TOPOLOGY_ROOT_ENGINEERING_RESULT_REVIEW.json','MODEL_SYMBOLIC_TOPOLOGY_INTERNAL_PAIR','MODEL_DREAM_SYMBOLIC_TOPOLOGY',arms,
    'Both seeded first populations and winners are identical. Fitness-directed subtree lineage is active:190 crossovers and178 mutations after the initial16 independent candidates; final fit9.01611min versus random9.73499, and final inner9.22321 versus9.70194 at equal384 candidate evaluations. Earlier epoch7 evolution is worse10.71986 versus9.70194, so search benefit is not uniform. Both learned functions are far weaker than4.98994min parent and select parent0; own refit deliberately skips candidate fitting. Actual full24-generation learned models persist and match fresh process separately from selected anchors. Existing IRLS start-to-end objectives decrease, without exact LAD/convergence/global search proof. All measured full-learned fit/inner raw Time outputs are finite, positive, and never hit final Time floor; internal expression clipping64 incidence was not measured. This fixed pilot stops, not a proof all symbolic architecture learning or deeper research is useless. No outer labels decoded or official reward. Feedback goes to independent proposer for a genuinely different causal choice, not extra generations/operators/rank/seed/penalty sweeps.',
    dict(source_sha256=sha(S/'main.py'),helper_gate_sha256=sha(ROOT/'reviews/SYMBOLIC_TOPOLOGY_SOURCE_ROOT_REVIEW.json'),compact_sha256=sha(E/'COMPACT.json'),postfit_domains_sha256=sha(ROOT/'reviews/SYMBOLIC_TOPOLOGY_POSTFIT_DOMAINS.json'),compact_curves_sha256=sha(ROOT/'reviews/SYMBOLIC_TOPOLOGY_COMPACT_CURVES.json')),
    actual_worker_calls=4,actual_selection_generation_transitions=48,actual_candidate_fits=total,actual_IRLS_updates=12*total,actual_total_linear_solves=13*total,first_seeded_population_identical=True,postfit_diagnostics_new_fits=0,full_author_reproduction=False,distinct_mechanism_deepening_eligible=True))
