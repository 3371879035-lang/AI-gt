"""Build independent full-trajectory auditor from the inspected earlier protocol."""
from common import ROOT
s=(ROOT/'audit_retrieval_v29.py').read_text().replace('retrieval_origin_v29','axial_origin_v30').replace('retrieval_model','axial_model').replace("'learned_retrieval'","'axial_context'")
start=s.index('                if not np.array_equal(a.memory_ids,model.memory_ids)');end=s.index('            chosen=',start)
s=s[:start]+'''                if not np.array_equal(a.memory_ids,model.memory_ids) or not torch.equal(a.memory_target,model.memory_target) or not np.array_equal(a.memory_x,model.memory_x):raise ValueError('FIT memory identity')
                if set(model.memory_ids)&set(d['query_ids']):raise ValueError('Query ID in memory')
                with torch.no_grad():value=model.fit_values()
                train_pred=model.decode(model.memory_x,value.detach().numpy());train_y=model.memory_y
                for offset in range(0,len(model.memory_ids),64):
                    excluded=model.memory_ids[offset:offset+64]
                    for ix in model.panel_indices(excluded):
                        if set(model.memory_ids[ix.numpy()])&set(excluded):raise ValueError('FIT query label in support')
            else:train_pred=model.predict(d['fit_x']);train_y=d['fit_y']
'''+s[end:]
s=s.replace("metric(d['fit_y'],train_pred)","metric(train_y,train_pred)")
start=s.index('                summary.update(key_gradient_norm_sum=');end=s.index('\n',start)
s=s[:start]+'''                summary.update(row_gradient_norm_sum=sum(e['row_attention_gradient_norm'] for e in events),feature_gradient_norm_sum=sum(e['feature_attention_gradient_norm'] for e in events),thinking_gradient_norm_sum=sum(e['thinking_gradient_norm'] for e in events),FIT_episode_query_exposures=sum(e['query_rows'] for e in events),all_episode_support_query_roles_disjoint=True)
'''.rstrip()+s[end:]
s=s.replace("[('fixed_label','dynamic_label','learned actual support'),('dynamic_label','dynamic_difference','key-difference label transfer'),('dynamic_difference','dynamic_difference_pc','same-auxiliary latent PC')]", "[('feature_only','alternating','row-context enabled'),('alternating','alternating_thinking','learned latent thinking rows'),('alternating_thinking','alternating_thinking_pc','same-auxiliary numerical-token PC')]")
s=s.replace("f'R_{origin}_{am}'","f'A_{origin}_{am}'").replace("f'R_{origin}_{bm}'","f'A_{origin}_{bm}'").replace("startswith('R_')","startswith('A_')")
s=s.replace("new_neighbor_set_turnover=cb['neighbor_set_turnover']","new_thinking_movement=cb['thinking_state_movement'],new_PC_movement=cb['PC_movement']")
if any(k in s for k in ('initial_memory_key','model.forward(',"'neighbor_set_turnover'",'retrieval_model','retrieval_origin_v29')):raise ValueError('Legacy audit field')
compile(s,'audit_axial_v30.py','exec');(ROOT/'audit_axial_v30.py').write_text(s,encoding='utf8')
launch=(ROOT/'launch_retrieval_audit_v29.py').read_text().replace('retrieval_origin_v29','axial_origin_v30').replace('audit_retrieval_v29.py','audit_axial_v30.py')
(ROOT/'launch_axial_audit_v30.py').write_text(launch,encoding='utf8')
print('Source-bound axial auditor prepared; not launched by this script')
