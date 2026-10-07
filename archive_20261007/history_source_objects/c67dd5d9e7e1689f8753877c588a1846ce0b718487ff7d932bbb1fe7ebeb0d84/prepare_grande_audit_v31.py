"""Prepare one independent audit, without changing any training snapshot."""
from common import ROOT
source=(ROOT/'audit_axial_v30.py').read_text()
source=source.replace("'axial_origin_v30'","'grande_origin_v31'").replace('from axial_model import state_hash','from grande_model import state_hash').replace("'axial_context'","'gradient_hard_tree'")
start=source.index("            if r['config']['method']=='gradient_hard_tree':\n                if not np.array_equal(a.memory_ids")
end=source.index("            chosen=next(c for c in curves",start)
source=source[:start]+"            train_pred=model.predict(d['fit_x']);train_y=d['fit_y']\n"+source[end:]
start=source.index("            if r['config']['method']=='gradient_hard_tree':\n                if a.pre.digest()")
end=source.index('            summaries.append',start)
source=source[:start]+'''            if r['config']['method']=='gradient_hard_tree':
                if a.pre.digest()!=model.pre.digest() or state_hash(a.reference.state_dict())!=state_hash(model.reference.state_dict()):raise ValueError('FIT normalization/reference')
                if not np.array_equal(a.fit_ids,model.fit_ids) or set(model.fit_ids)&set(d['query_ids']):raise ValueError('FIT IDs')
                summary.update(feature_gradient_norm_sum=sum(e['feature_gradient_norm'] for e in events),
                    threshold_gradient_norm_sum=sum(e['threshold_gradient_norm'] for e in events),
                    response_gradient_norm_sum=sum(e['response_gradient_norm'] for e in events),
                    global_weight_gradient_norm_sum=sum(e['global_weight_gradient_norm'] for e in events),
                    leaf_weight_gradient_norm_sum=sum(e['leaf_weight_gradient_norm'] for e in events),
                    FIT_row_exposures=sum(e['rows'] for e in events),hard_paths_exact=all(c['hard_path_mass_exact'] for c in curves),
                    reference_unchanged=all(c['reference_unchanged'] for c in curves))
'''+source[end:]
source=source.replace("[('feature_only','alternating','row-context enabled'),('alternating','alternating_thinking','learned latent thinking rows'),('alternating_thinking','alternating_thinking_pc','same-auxiliary numerical-token PC')]","[('fixed_uniform','learned_uniform','joint hard routing'),('learned_uniform','learned_global','global estimator weights'),('learned_global','learned_leaf','active leaf instance weights')]")
source=source.replace("f'A_{origin}_{am}'","f'G_{origin}_{am}'").replace("f'A_{origin}_{bm}'","f'G_{origin}_{bm}'").replace("startswith('A_')","startswith('G_')")
source=source.replace("new_thinking_movement=cb['thinking_state_movement'],new_PC_movement=cb['PC_movement']","new_threshold_movement=cb['threshold_RMS_movement'],new_feature_turnover=cb['route_feature_turnover'],new_leaf_weight_movement=cb['leaf_weight_RMS_movement']")
source=source.replace('Selected leave-self-out FIT metric','Selected FIT metric').replace('Selected leave-self-out','Selected')
if 'memory_' in source or 'thinking_state' in source or 'A_time_' in source:raise ValueError('Stale context audit')
(ROOT/'audit_grande_v31.py').write_text(source,encoding='utf8')
launcher=(ROOT/'launch_axial_audit_v30.py').read_text().replace('axial_origin_v30','grande_origin_v31').replace('audit_axial_v30.py','audit_grande_v31.py')
(ROOT/'launch_grande_audit_v31.py').write_text(launcher,encoding='utf8')
compile(source,'audit_grande_v31.py','exec');compile(launcher,'launch_grande_audit_v31.py','exec')
print(dict(prepared=True,started=False))
