"""Read-only predecessor evidence. Writes only this new owned directory."""
import hashlib,json,pathlib
HERE=pathlib.Path(__file__).resolve().parent
ROOT=HERE.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
bindings=[];summaries={}
previous=ROOT/'model_dream/after_hodge_feedback/actual_engineering'
for p in sorted(previous.rglob('*.json')):
    v=json.loads(p.read_text('utf-8'));curves=v.get('curves');entry=dict(path=str(p),sha256=sha(p),fully_parsed=True)
    if curves:
        # Every risk and diagnostic row is consumed, including nonselected rows.
        for row in curves:
            for value in [row['fit_time_mae_min'],row.get('selection_time_mae_min',0)]:
                if not isinstance(value,(int,float)):raise ValueError('Curve schema')
        entry['curve_rows']=len(curves)
        key=str(p.relative_to(previous)).replace('\\','/')
        summary=dict(first=curves[0],last=curves[-1],complete_risk_trajectory=[{k:row[k] for k in ('epoch','fit_time_mae_min','selection_time_mae_min') if k in row} for row in curves],gradient_max_over_trajectory={name:max(row.get('gradient_max',{}).get(name,0) for row in curves) for name in ('selectors','thresholds','leaf','leaf_weight')},diagnostic_range={key:[min(row['diagnostics'][key] for row in curves),max(row['diagnostics'][key] for row in curves)] for key in curves[0]['diagnostics'] if isinstance(curves[0]['diagnostics'][key],(int,float))})
        if 'selection_time_mae_min' in curves[0]:
            best=min(curves,key=lambda r:r['selection_time_mae_min']);summary['minimum']=best;summary['whole_recipe_selection']=v['selected_settings'];summary['observed_gap_min']=best['selection_time_mae_min']-best['fit_time_mae_min']
        summaries[key]=summary
    if p.name=='REPORT.json':
        entry['complete_report_keys']=list(v);entry['actual_domains']=v['actual_domains'];entry['actual_backward_FD']=v['actual_backward_FD'];entry['phase_reports']=v['phase_reports'];entry['fit_states']={phase:{**{k:value for k,value in state.items() if k!='fit_indices'},'fit_indices_count':len(state['fit_indices']),'fit_indices_canonical_sha256':hashlib.sha256(json.dumps(state['fit_indices'],separators=(',',':')).encode()).hexdigest()} for phase,state in v['fit_states'].items()};entry['same_fresh']=v['same_process_bitwise'] and v['fresh_process_bitwise'];entry['Iron_bitwise']=v['Iron_bitwise']
    bindings.append(entry)
review_names=['LEAF_COMPETITION_ROOT_ENGINEERING_RESULT_REVIEW.json','FOREST_CASCADE_ROOT_ENGINEERING_RESULT_REVIEW.json','HODGE_POTENTIAL_ROOT_ENGINEERING_RESULT_REVIEW.json','CONTRACTIVE_DEPTH_ROOT_RESULT_REVIEW.json','MEDIAN_MEMORY_ROOT_ENGINEERING_RESULT_REVIEW.json','BERNSTEIN_IRON_ROOT_RESULT_REVIEW.json','RESPONSE_TRANSPORT_ROOT_ENGINEERING_RESULT_REVIEW.json','SOBOLEV_COMPONENT_ROOT_ENGINEERING_RESULT_REVIEW.json','INPUT_DEFORMATION_ROOT_ENGINEERING_RESULT_REVIEW.json','PHYSICAL_CURVATURE_ROOT_ENGINEERING_RESULT_REVIEW.json','LOCAL_RFM_ROOT_ENGINEERING_RESULT_REVIEW.json']
reviews=[]
for name in review_names:
    p=ROOT/'reviews'/name
    if not p.exists():raise FileNotFoundError(p)
    v=json.loads(p.read_text('utf-8'));reviews.append(dict(path=str(p),sha256=sha(p),fully_parsed=True,diagnosis=v.get('diagnosis'),decision=v.get('decision'),actual_fits=v.get('actual_fits'),actual_epochs=v.get('actual_epochs'),bindings=v.get('bindings',v.get('result_bindings')),same_epoch_internal_comparison=v.get('same_epoch_internal_comparison')))
out=dict(status='READ_BOUND_COMPLETE_ACTUAL_PREDECESSOR',predecessor_bindings=bindings,all_stage_curves=summaries,actual_root_reviews=reviews,causal_boundary='Leaf competition healthy, active57.3effective trees and no clamping/collapse. Selected102 versus47 gain is wholeadaptive recipe; at47 opposite ranking, at82 competition better. Still0.99596min worse W07. Fixed recipe STOP; no convergence/universal failure claim.',common_feedback='Independent cold representations learn but do not reproduce the strong function; this is observed recipe-specific generalization/representation gap, not established irreducible noise. No numerical failures justify retry. Inspect actual field-conditioned function structure rather than more tree/dense parameters.')
(HERE/'ACTUAL_HISTORY.json').write_text(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False)+'\n','utf-8')
for name,v in summaries.items():
    print(name)
    for row in v['complete_risk_trajectory']:print(','.join(str(row[k]) for k in ('epoch','fit_time_mae_min','selection_time_mae_min') if k in row))
print(json.dumps(dict(bound_files=len(bindings),reviews=len(reviews),all_risk_rows=sum(len(v['complete_risk_trajectory']) for v in summaries.values()))))
