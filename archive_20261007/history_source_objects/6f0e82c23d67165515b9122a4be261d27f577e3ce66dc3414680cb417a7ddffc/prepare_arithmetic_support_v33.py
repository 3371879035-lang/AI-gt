"""Prepare independent audit/freeze helpers, without launching any fitting."""
from common import ROOT
freeze=(ROOT/'freeze_column_v32.py').read_text(encoding='utf8')
freeze=freeze.replace('column_origin_v32','arithmetic_origin_v33').replace('column_compression_v32','arithmetic_attention_v33').replace('column_model.py','arithmetic_model.py').replace('test_column.py','test_arithmetic.py').replace("checks['tests']!=30","checks['tests']!=33").replace('COLUMN_COMPRESSION_ORIGIN_PROPOSAL.json','ARITHMETIC_INTERACTION_ORIGIN_PROPOSAL.json')
freeze=freeze.replace("text.replace(\"'grande_origin_v31_source'):\",\"'grande_origin_v31_source','arithmetic_attention_v33'):\")", "text.replace(\"'column_compression_v32'):\",\"'column_compression_v32','arithmetic_attention_v33'):\")")
freeze=freeze.replace("text.replace(\"'grande_origin_v31_source') and\", \"'grande_origin_v31_source','arithmetic_attention_v33') and\")", "text.replace(\"'column_compression_v32') and\", \"'column_compression_v32','arithmetic_attention_v33') and\")")
freeze=freeze.replace("text.replace(\"'grande_origin_v31'):\",\"'grande_origin_v31','arithmetic_origin_v33'):\")", "text.replace(\"'column_origin_v32'):\",\"'column_origin_v32','arithmetic_origin_v33'):\")")
(ROOT/'freeze_arithmetic_v33.py').write_text(freeze,encoding='utf8')
text=(ROOT/'audit_grande_v31.py').read_text(encoding='utf8').replace('grande_origin_v31','arithmetic_origin_v33').replace('from grande_model import','from arithmetic_model import').replace("'gradient_hard_tree'","'arithmetic_attention'")
start=text.index("                if a.pre.digest()!=model.pre.digest() or state_hash(a.reference")
end=text.index('            summaries.append(summary)',start)
text=text[:start]+'''                if a.pre.digest()!=model.pre.digest():raise ValueError('FIT normalization')
                if not np.array_equal(a.fit_ids,model.fit_ids) or set(model.fit_ids)&set(d['query_ids']):raise ValueError('FIT IDs')
                summary.update(numeric_gradient_norm_sum=sum(e['numeric_gradient_norm'] for e in events),
                    second_stream_gradient_norm_sum=sum(e['second_stream_gradient_norm'] for e in events),
                    prompt_gradient_norm_sum=sum(e['prompt_gradient_norm'] for e in events),
                    FIT_row_exposures=sum(e['rows'] for e in events),
                    exponential_saturation_max=max(c['exp_saturation_fraction'] for c in curves))
'''+text[end:]
old="[('fixed_uniform','learned_uniform','joint hard routing'),('learned_uniform','learned_global','global estimator weights'),('learned_global','learned_leaf','active leaf instance weights')]"
new="[('data_additive','data_product','same allocated streams arithmetic operator'),('prompt_additive','prompt_product','same prompt two-stream arithmetic operator'),('data_product','prompt_product','shared prompt instead of data queries'),('prompt_product','prompt_product_pc','same-auxiliary numeric PC')]"
if old not in text:raise ValueError('Pair audit template changed')
text=text.replace(old,new).replace("f'G_{origin}_{am}'","f'M_{origin}_{am}'").replace("f'G_{origin}_{bm}'","f'M_{origin}_{bm}'").replace("r['role'].startswith('G_')","r['role'].startswith('M_')")
text=text.replace("new_threshold_movement=cb['threshold_RMS_movement'],new_feature_turnover=cb['route_feature_turnover'],new_leaf_weight_movement=cb['leaf_weight_RMS_movement']", "new_numeric_movement=cb['numeric_RMS_movement'],new_prompt_movement=cb['prompt_RMS_movement'],new_PC_movement=cb['PC_movement'],new_exp_saturation=cb['exp_saturation_fraction']")
if 'reference.state_dict' in text or 'hard_path_mass_exact' in text:raise ValueError('Stale audit assumptions')
(ROOT/'audit_arithmetic_v33.py').write_text(text,encoding='utf8')
launch=(ROOT/'launch_grande_audit_v31.py').read_text(encoding='utf8').replace('grande_origin_v31','arithmetic_origin_v33').replace('audit_grande_v31.py','audit_arithmetic_v33.py')
(ROOT/'launch_arithmetic_audit_v33.py').write_text(launch,encoding='utf8')
for name,s in [('freeze',freeze),('audit',text),('launch',launch)]:compile(s,name,'exec')
print(dict(support_prepared=True,no_training_or_audit_started=True))
