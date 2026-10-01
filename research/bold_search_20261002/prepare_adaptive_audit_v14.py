"""Specialize the independent audit before any new results are reviewed."""
from common import ROOT

dest=ROOT/'audit_adaptive_v14.py'
if dest.exists():raise FileExistsError('Do not silently replace a prepared reviewer')
text=(ROOT/'audit_neighborhood_v13.py').read_text(encoding='utf8')
changes={
    "phase=ROOT/'neighborhood_origin_v13'":"phase=ROOT/'adaptive_origin_v14'",
    "('warm_model','risk_model','honest_model')":"('warm_model','risk_model','adaptive_model','honest_model')",
    "('warm_t2','risk_t2')":"('warm_t2','risk_t2','adaptive_t2')",
    "if result['config']['method']=='risk_t2':":"if result['config']['method'] in ('risk_t2','adaptive_t2'):",
    "result['config']['risk']=='sam'":"result['config']['risk'] in ('sam','asam')",
    "if len(inner_values)!=27":"if len(inner_values)!=30",
}
for a,b in changes.items():
    if a not in text:raise ValueError('Independent review specialization anchor missing')
    text=text.replace(a,b)
needle="    raise ValueError('Pre-truth actual historical gate missing')"
text=text.replace(needle,needle+"\nif not gate['six_actual_V13_SAM_numerical_trajectories_exact']:\n    raise ValueError('Actual SAM numerical control gate missing')")
start=text.index('paired=[]');end=text.index("replay=read(phase/'POLICY_REPLAY.json')",start)
text=text[:start]+'''for fold in ('dev0','dev1','dev2'):
    for name in ('S_continue','S_field_expand'):
        a=phase/'results'/f'inner_{name}_{fold}';b=ROOT/'neighborhood_origin_v13/results'/f'inner_{name}_{fold}'
        pa=dict(np.load(a/'prediction.npz',allow_pickle=False));pb=dict(np.load(b/'prediction.npz',allow_pickle=False))
        clean=lambda curves:[{k:v for k,v in c.items() if k!='epoch_optimizer_seconds'} for c in curves]
        if not np.array_equal(pa['prediction'],pb['prediction']) or not np.array_equal(pa['query_ids'],pb['query_ids']) or read(a/'RESULT.json')['steps']!=read(b/'RESULT.json')['steps'] or clean(read(a/'CURVES.json'))!=clean(read(b/'CURVES.json')):
            raise ValueError('Actual prior SAM trajectory differs')
        controls.append(dict(current=a.name,actual_prior=b.name,prediction_ID_epoch_numerical_CURVES_exact=True,only_elapsed_timing_excluded=True))
paired=[]
for fold in ('dev0','dev1','dev2'):
    rows={r['role']:r for r in outer['rows'] if r['fold']==fold}
    roles=('N_continue','N_field_expand','S_continue','S_field_expand','A_continue','A_field_expand','A_hidden_block')
    values={role:rows[role]['metrics']['score'] for role in roles}
    paired.append(dict(fold=fold,
        adaptive_continue_vs_actual_SAM=values['A_continue']-values['S_continue'],
        adaptive_expand_vs_actual_SAM=values['A_field_expand']-values['S_field_expand'],
        adaptive_continue_vs_actual_ordinary=values['A_continue']-values['N_continue'],
        adaptive_expand_vs_actual_ordinary=values['A_field_expand']-values['N_field_expand'],
        adaptive_continue_vs_actual_strong_parent=rows['A_continue']['delta_vs_actual_previous_winner'],
        adaptive_expand_vs_actual_strong_parent=rows['A_field_expand']['delta_vs_actual_previous_winner'],
        adaptive_hidden_vs_actual_strong_parent=rows['A_hidden_block']['delta_vs_actual_previous_winner'],
        selected_epochs={k:rows[k]['steps'] for k in roles}))
''' + text[end:]
text=text.replace("'First-order fixed-neighborhood FIT risk contrasted with actual ordinary training and two-step exposure.'",
                  "'Scale-conditioned ellipsoid contrasted with actual Euclidean SAM and ordinary training; not equal raw radius.'")
text=text.replace("'Two passes expose computation cost, not equal optimizer updates; counters and time are recorded.'",
                  "'Actual normalized radius checked; GELU/eta do not justify claiming all paper scale symmetries here.'")
dest.write_text(text,encoding='utf8')
print(dest)
