"""Allocate independent source-bound full-trajectory auditor without starting it."""
from common import ROOT
t=(ROOT/'audit_arithmetic_v33.py').read_text(encoding='utf8')
t=t.replace("phase=ROOT/'arithmetic_origin_v33'","phase=ROOT/'relation_origin_v34'")
t=t.replace('from arithmetic_model import state_hash','from relation_model import state_hash')
t=t.replace("('arithmetic_attention','numerical_embedding')","('relation_graph','arithmetic_attention','numerical_embedding')")
t=t.replace("r['config']['method']=='arithmetic_attention':a.bind_ids","r['config']['method'] in ('relation_graph','arithmetic_attention'):a.bind_ids")
marker="            summaries.append(summary);rebuilt=True"
extra="""            if r['config']['method']=='relation_graph':
                if a.pre.digest()!=model.pre.digest() or not np.array_equal(a.fit_ids,model.fit_ids):
                    raise ValueError('Graph FIT normalization/IDs')
                summary.update(numeric_gradient_norm_sum=sum(e['numeric_gradient_norm'] for e in events),
                    topology_gradient_norm_sum=sum(e['topology_gradient_norm'] for e in events),
                    relation_gradient_norm_sum=sum(e['relation_gradient_norm'] for e in events),
                    readout_gradient_norm_sum=sum(e['readout_gradient_norm'] for e in events),
                    FIT_row_exposures=sum(e['rows'] for e in events),
                    max_closed_edge_mass=max(c['closed_edge_mass_max'] for c in curves))
                mode=r['config']['mechanism']
                if not mode.startswith('learned'):
                    for b in a.net.blocks:
                        if b.attention.col_head.requires_grad or b.attention.col_tail.requires_grad:
                            raise ValueError('Frozen column state trainable')
                if mode=='learned_fixed_relation' and any(b.attention.relation.requires_grad for b in a.net.blocks):
                    raise ValueError('Fixed relation trainable')
"""
if marker not in t:raise ValueError('Audit template marker')
t=t.replace(marker,extra+marker)
start=t.index("            for am,bm,label in ")
end=t.index("        comparisons.append",start)
t=t[:start]+"""            for am,bm,label in [('unmasked_mean','unmasked_readout','dedicated across-layer readout'),
                    ('unmasked_readout','frozen_graph','fixed shared connectivity'),
                    ('frozen_graph','learned_graph','learned shared global topology'),
                    ('learned_fixed_relation','learned_graph','sample diagonal relation'),
                    ('learned_graph','learned_graph_pc','same auxiliary numeric PC')]:
                a,b=inner[f'F_{origin}_{am}'],inner[f'F_{origin}_{bm}']
                ca,cb=a['curves'][-1],b['curves'][-1]
                if a['curves'][0]['actual_parameter_sha256']!=b['curves'][0]['actual_parameter_sha256'] or a['actual_updates']!=b['actual_updates']:
                    raise ValueError('Paired initial tensors/exposure')
                pairs.append(dict(origin=origin,label=label,actual=a['config'],new=b['config'],
                    initial_tensors_and_update_budget_equal=True,
                    completed_FIT_delta=cb['training']['score']-ca['training']['score'],
                    completed_inner_delta=cb['selection']['score']-ca['selection']['score'],
                    new_completed_FIT=cb['training']['score'],new_completed_inner=cb['selection']['score'],
                    new_topology_movement=cb['topology_RMS_movement'],new_relation_movement=cb['relation_RMS_movement'],
                    new_edge_changes=cb['graph_edge_changes'],new_graph_density=cb['graph_density'],
                    new_backoff_fraction=cb['backoff_fraction'],new_PC_movement=cb['PC_movement'],
                    new_closed_edge_mass=cb['closed_edge_mass_max']))
"""+t[end:]
t=t.replace("r['role'].startswith('M_')","r['role'].startswith('F_')")
compile(t,'audit_relation_v34.py','exec')
(ROOT/'audit_relation_v34.py').write_text(t,encoding='utf8')
l=(ROOT/'launch_arithmetic_audit_v33.py').read_text(encoding='utf8').replace('arithmetic_origin_v33','relation_origin_v34').replace('audit_arithmetic_v33.py','audit_relation_v34.py')
compile(l,'launch_relation_audit_v34.py','exec')
(ROOT/'launch_relation_audit_v34.py').write_text(l,encoding='utf8')
print(dict(audit_source_prepared=True,started=False))
