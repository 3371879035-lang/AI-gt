"""Complete model-authored forest pair feedback, no outer reward."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'reviews'))
from runner import read,put,sha,now
from close_open_frontiers import save
if __name__=='__main__':
    S=ROOT/'model_dream/after_local_rfm_feedback';E=S/'actual_engineering';C=read(E/'COMPACT.json')
    assert C['status']=='ENGINEERING_COMPLETE' and not C['pending'];arms={};curves={};trees=0
    for arm,v in C['results'].items():
        s=v['summary'];q=read(E/'PRIVATE'/arm/'CURVES.json');r=read(E/'PRIVATE'/arm/'REPORT.json')
        assert v['exit_code']==0 and s['same_cold_exact'] and s['fresh_cold_exact'] and s['iron_unchanged'] and s['minimum_available_gib']>=5
        assert s['selected_epoch']==0 and len(q['selection'])==4 and len(q['refit'])==1
        d=r['selection_diagnostics'];assert d['fit_rows']==1100 and d['layers_trained']==3 and not d['query_labels_in_fit']
        assert r['refit_diagnostics']['fit_rows']==1376 and r['refit_diagnostics']['layers_trained']==0
        for z in d['layer_trace']:
            assert z['forest_tree_counts']==[64,64] and all(t['minimum']>0 for t in z['oob_tree_counts']);trees+=sum(z['forest_tree_counts'])
        curves[arm]=q
        arms[arm]=dict(selected_epoch=0,parent_inner_min=s['parent_inner_mae_min'],learned_inner_trajectory_min=[z['selection_time_mae_min'] for z in q['selection'][1:]],learned_fit_trajectory_min=[z['fit_time_mae_min'] for z in q['selection'][1:]],layer_trace=d['layer_trace'],same_fresh_cold=True,persistence_scope='Selected origin0 only; no actual learnedforest coldload claimed',curves_sha256=sha(E/'PRIVATE'/arm/'CURVES.json'),report_sha256=sha(E/'PRIVATE'/arm/'REPORT.json'),minimum_available_gib=s['minimum_available_gib'])
    assert curves['zero_features']['selection'][1]==curves['cascade']['selection'][1] and trees==768
    print(save('FOREST_CASCADE_ROOT_ENGINEERING_RESULT_REVIEW.json','MODEL_FOREST_CASCADE_INTERNAL_PAIR','MODEL_DREAM_JOINT_TARGET_OOB_FOREST_CASCADE',arms,'Identical first-layer actual function. Semantic OOB cascade lowers final internalTimeMAE12.062506 to10.165066min and fit10.007618 to6.940869min versus nativeforest zero-feature control. Real representation effect, but both remain far worse than matchingW074.989936min and select origin0. Six learnedlayers768trees actually executed, refit chosen0 executes no trees; maximum1536 not claimed actual. OOB coverage healthy and active semantic coordinates, directtree exclusion only, not fullpipeline honesty. Current graph/risk remains weak; jointtarget split objective, axisrepresentation and mean serving confounded, no unique cause or noise-floor claim. Stop fixed recipe; model may choose genuinely different mechanism from full feedback.',dict(source_sha256=sha(S/'main.py'),helper_sha256=sha(E/'run.py'),compact_sha256=sha(E/'COMPACT.json'),source_gate_sha256=sha(ROOT/'reviews/FOREST_CASCADE_SOURCE_ROOT_REVIEW.json')),actual_fits=4,actual_layers=6,actual_tree_fits=trees,formal_training_authorized=False))
