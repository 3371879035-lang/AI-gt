"""Prepare independent inference/whole-chain auditing for the new field state."""
from common import ROOT
p=ROOT/'audit_shared_v22.py'
if p.exists():raise FileExistsError('Never overwrite active audit')
t=(ROOT/'audit_soft_v21.py').read_text(encoding='utf8')
changes={
"phase = ROOT/'soft_origin_v21'":"phase = ROOT/'shared_origin_v22'",
"actual_hard_V20_three_full_trajectories_exact":"actual_soft_V21_three_full_trajectories_exact",
"soft = importlib.import_module('soft_model'); hard = importlib.import_module('posterior_model')":"soft = importlib.import_module('soft_model'); field = importlib.import_module('field_model'); hard = importlib.import_module('posterior_model')",
"('soft_posterior_trees','posterior_additive_trees')":"('soft_posterior_trees','shared_field_posterior')",
"mod = soft if r['config']['method'] == 'soft_posterior_trees' else hard":"mod = field if r['config']['method'] == 'shared_field_posterior' else soft",
"r['config'].get('bandwidth', 'hard')":"r['config'].get('fields', 'old_soft')",
"if mod is soft:":"if mod in (soft,field):",
"r['config']['method'] == 'soft_posterior_trees':":"r['config']['method'] in ('soft_posterior_trees','shared_field_posterior'):",
"names = ['B_time_mean']+[c['id'] for c in soft.recommended_configs()]":"names = ['S_time_fixed']+[c['id'] for c in field.recommended_configs()]",
"('B_time_mean','B_time_mean')":"('S_time_fixed','S_time_fixed')",
"'posterior_origin_v20' if current == 'B_time_mean'":"'soft_origin_v21' if current == 'S_time_fixed'",
"current == 'B_time_mean'":"current == 'S_time_fixed'"
}
for a,b in changes.items():
    if a not in t:raise ValueError('Audit anchor '+a)
    t=t.replace(a,b)
start=t.index('def check_soft_bank(');end=t.index('\n\nfor path in sorted',start)
check='''def check_soft_bank(c, x):
    shared = hasattr(c, 'shared')
    state = (c.cuts,c.scales,c.draws,c.sigmas,c.center,c.width)
    if shared: state = state+(c.field_states,)
    if c.bank_sha256 != soft.digest(state): raise ValueError('Actual bank identity')
    if len(c.draws)!=c.settings['retain'] or len(c.sigmas)!=len(c.draws):raise ValueError('Incomplete bank')
    g=(field.FieldGeometry if shared else soft.SoftGeometry)(x[:,:22],c.settings['max_depth'],c.settings['min_leaf'],c.settings['cut_count'])
    if g.cuts!=c.cuts or not np.array_equal(g.scales,c.scales):raise ValueError('FIT cuts/scales')
    sweeps=c.settings['burn']+c.settings['retain']*c.settings['thin']
    if len(c.trajectory)!=sweeps or any(e['partial_sum_max_error']>1e-10 for e in c.trajectory):raise ValueError('Complete valid sweeps')
    if any(e['bandwidth_proposed'] for e in c.trajectory):raise ValueError('Fixed bandwidth moved')
    if shared:
        if len(c.field_states)!=len(c.draws):raise ValueError('Field state bank identity')
        if any(e['field_proposed'] for e in c.trajectory[:c.settings['burn']]):raise ValueError('Shared uniform burn violated')
        if not c.shared and any(e['field_proposed'] for e in c.trajectory):raise ValueError('Uniform field state moved')
        for s in c.field_states:field.probability_state(s,22)
        if not np.array_equal(c.final_field_probabilities,c.field_states[-1]):raise ValueError('Final actual field state')
    if any(not np.isfinite(s) or s<=0 for s in c.sigmas):raise ValueError('Positive variance')
    for k,(trees,values,taus) in enumerate(c.draws):
        if len(trees)!=c.settings['trees'] or len(values)!=len(trees) or len(taus)!=len(trees):raise ValueError('Tree bank count')
        for tree,value,tau in zip(trees,values,taus):
            st=g.states(tree)
            if {p for p,(t,_,_) in st.items() if t is None}!=set(value):raise ValueError('FIT leaf identity')
            if tau!=.1 or any(not np.isfinite(v) for v in value.values()):raise ValueError('Fixed soft bank values')
        if shared:
            counts,_=g.field_statistics(trees);e=c.trajectory[c.settings['burn']+(k+1)*c.settings['thin']-1]
            for name,value in field.field_summary(c.field_states[k],counts).items():
                if abs(e[name]-value)>1e-12:raise ValueError('Actual field summary not actual state')
    if shared:
        counts,_=g.field_statistics(c.draws[-1][0])
        if not np.array_equal(counts,c.final_counts):raise ValueError('Current count vs actual final tree')
    f=c.functions(x[:,:22]);median=c.decode(x[:,:22],'predictive_median')
    if np.abs(ndtr((median[None]-f)/(np.array(c.sigmas)[:,None]*c.width)).mean(0)-.5).max()>1e-10:raise ValueError('Actual CDF median')
'''
t=t[:start]+check+t[end:]
anchor="actual_bandwidth_accepts=sum(e.get('bandwidth_accepted',0) for e in events),"
t=t.replace(anchor,anchor+" actual_field_accepts=sum(e.get('field_accepted',0) for e in events),\n                field_probability_L1_motion=sum(e.get('field_probability_L1_change',0.) for e in events),")
start=t.index("    a = complete_models[f'inner_S_time_adaptive_")
end=t.index("replay = read(phase/'POLICY_REPLAY.json')",start)
pair='''    a=complete_models[f'inner_F_time_shared_{fold}'];b=complete_models[f'inner_F_time_last_{fold}'];u=complete_models[f'inner_F_time_uniform_{fold}']
    da=complete_models[f'inner_F_direct_shared_{fold}'];du=complete_models[f'inner_F_direct_uniform_{fold}']
    if a.chains[0].bank_sha256!=b.chains[0].bank_sha256:raise ValueError('Actual shared bank mean/last')
    burn=a.chains[0].settings['burn']
    for ca,cb in [(a.chains[0],u.chains[0])]+list(zip(da.chains,du.chains)):
        if ca.burn_state_sha256!=cb.burn_state_sha256 or ca.trajectory[:burn]!=cb.trajectory[:burn]:raise ValueError('Actual uniform/shared burn')
    rows={r['role']:r for r in outer['rows'] if r['fold']==fold}
    cv={n:read(phase/'results'/f'inner_{n}_{fold}'/'CURVES.json') for n in names}
    paired.append(dict(fold=fold,same_actual_learned_bank_mean_last=True,same_actual_uniform_field_burn_Time_and_dual=True,
        completed_shared_minus_uniform_Time_FIT=cv['F_time_shared'][-1]['training']['score']-cv['F_time_uniform'][-1]['training']['score'],
        completed_shared_minus_uniform_Time_inner=cv['F_time_shared'][-1]['selection']['score']-cv['F_time_uniform'][-1]['selection']['score'],
        completed_shared_minus_uniform_direct_FIT=cv['F_direct_shared'][-1]['training']['score']-cv['F_direct_uniform'][-1]['training']['score'],
        completed_shared_minus_uniform_direct_inner=cv['F_direct_shared'][-1]['selection']['score']-cv['F_direct_uniform'][-1]['selection']['score'],
        completed_uniform_field_minus_actual_soft_inner=cv['F_time_uniform'][-1]['selection']['score']-cv['S_time_fixed'][-1]['selection']['score'],
        completed_mean_minus_last_inner=cv['F_time_shared'][-1]['selection']['score']-cv['F_time_last'][-1]['selection']['score'],
        full_shared_diagnostics=cv['F_time_shared'][-1]['diagnostics'],
        completed_FIT={n:cv[n][-1]['training']['score'] for n in names},
        completed_inner={n:cv[n][-1]['selection']['score'] for n in names},
        selected_steps={n:rows[n]['steps'] for n in names},
        deltas_vs_actual_strong_parent={n:rows[n]['delta_vs_actual_previous_winner'] for n in names}))
'''
t=t[:start]+pair+t[end:]
t=t.replace("print(dict(reviewed=len(evidence), paired=paired, winner_aggregates=outer['aggregates']))","print(dict(reviewed=len(evidence),paired=paired,winner_aggregates=outer['aggregates']))")
p.write_text(t,encoding='utf8');print(str(p))
