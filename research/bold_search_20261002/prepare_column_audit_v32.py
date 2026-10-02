"""Prepare the source-bound audit, without starting or changing model training."""
from common import ROOT
text=(ROOT/'audit_axial_v30.py').read_text(encoding='utf8')
text=text.replace("phase=ROOT/'axial_origin_v30'", "phase=ROOT/'column_origin_v32'")
text=text.replace('from axial_model import state_hash','from column_model import state_hash')
text=text.replace("'axial_context'","'column_compression'")
text=text.replace("thinking_gradient_norm_sum=sum(e['thinking_gradient_norm'] for e in events)",
    "column_gradient_norm_sum=sum(e['column_gradient_norm'] for e in events),inducing_gradient_norm_sum=sum(e['inducing_gradient_norm'] for e in events),query_scaling_gradient_norm_sum=sum(e['query_scaling_gradient_norm'] for e in events)")
old="[('feature_only','alternating','row-context enabled'),('alternating','alternating_thinking','learned latent thinking rows'),('alternating_thinking','alternating_thinking_pc','same-auxiliary numerical-token PC')]"
new="[('row_only','induced_column','target-aware inducing column sets'),('induced_column','length_scaling','learned support-length scaling'),('length_scaling','query_scaling','query-adaptive QASSMax gate'),('query_scaling','query_scaling_pc','same-auxiliary numerical-token PC')]"
if old not in text:raise ValueError('Audit pairing template changed')
text=text.replace(old,new).replace("f'A_{origin}_{am}'","f'C_{origin}_{am}'").replace("f'A_{origin}_{bm}'","f'C_{origin}_{bm}'")
text=text.replace("new_thinking_movement=cb['thinking_state_movement']", "new_column_state_RMS=cb['column_state_RMS']")
text=text.replace("r['role'].startswith('A_')","r['role'].startswith('C_')")
if 'thinking_gradient_norm' in text:raise ValueError('Stale update event field')
(ROOT/'audit_column_v32.py').write_text(text,encoding='utf8')
launch=(ROOT/'launch_axial_audit_v30.py').read_text(encoding='utf8').replace('axial_origin_v30','column_origin_v32').replace('audit_axial_v30.py','audit_column_v32.py')
(ROOT/'launch_column_audit_v32.py').write_text(launch,encoding='utf8')
compile(text,'audit_column_v32.py','exec');compile(launch,'launch_column_audit_v32.py','exec')
print(dict(audit_prepared=True,training_or_audit_started=False))
