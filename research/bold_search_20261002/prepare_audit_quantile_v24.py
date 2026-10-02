"""Prepare source-bound augmented-posterior audit, never reselect checkpoint."""
from common import ROOT
p=ROOT/'audit_quantile_v24.py'
if p.exists():raise FileExistsError('Preserve independent audit')
t=(ROOT/'audit_rank_v23.py').read_text(encoding='utf8')
t=t.replace("phase = ROOT/'rank_origin_v23'","phase = ROOT/'quantile_origin_v24'")
t=t.replace('actual_raw_V22_nine_full_trajectories_exact','actual_Gaussian_twelve_full_trajectories_exact')
t=t.replace("rank = importlib.import_module('rank_model')","rank = importlib.import_module('rank_model'); quantile = importlib.import_module('quantile_model')")
t=t.replace("('shared_field_posterior','rank_field_posterior')","('shared_field_posterior','rank_field_posterior','latent_quantile_posterior')")
t=t.replace("    shared = hasattr(c, 'shared')","    shared = hasattr(c, 'shared')\n    augmented = hasattr(c, 'latent_states')")
t=t.replace("    if shared: state = state+(c.field_states,)","    if shared: state = state+(c.field_states,)\n    if augmented: state = state+(c.latent_states,)")
before="    if np.abs(ndtr((median[None]-f)/(np.array(c.sigmas)[:,None]*c.width)).mean(0)-.5).max()>1e-10:raise ValueError('Actual CDF median')"
after="""    if augmented:
        if np.abs(quantile.laplace_mixture_median(f,np.array(c.sigmas)*c.width)-median).max()>1e-10:raise ValueError('Laplace median decoder')
        from primitives import laplace_mixture_cdf
        if np.abs(laplace_mixture_cdf(median,f,np.array(c.sigmas)*c.width)-.5).max()>1e-10:raise ValueError('Actual Laplace CDF median')
        if len(c.latent_states)!=len(c.draws):raise ValueError('FIT row latent bank count')
        for k,v in enumerate(c.latent_states):
            e=c.trajectory[c.settings['burn']+(k+1)*c.settings['thin']-1]
            if v.shape!=(len(x),) or not np.isfinite(v).all() or (v<=0).any() or e['latent_state_sha256']!=soft.digest(v):raise ValueError('Actual FIT row latent bank identity')
            if abs(c.sigmas[k]-2*e['conditional_sigma_normalized'])>1e-14:raise ValueError('Laplace scale factor')
        if sum(e['latent_L1_mean_change'] for e in c.trajectory)<=0 or sum(e['sigma_absolute_change'] for e in c.trajectory)<=0:raise ValueError('Augmented sampler inactive')
    elif np.abs(ndtr((median[None]-f)/(np.array(c.sigmas)[:,None]*c.width)).mean(0)-.5).max()>1e-10:raise ValueError('Actual Gaussian CDF median')"""
if before not in t:raise ValueError('CDF anchor')
t=t.replace(before,after)
t=t.replace("    if r['config']['method']=='rank_field_posterior':","    if hasattr(model,'rank_map'):")
t=t.replace("            mod = rank if r['config']['method']=='rank_field_posterior' else field","            mod = quantile if r['config']['method']=='latent_quantile_posterior' else rank if r['config']['method']=='rank_field_posterior' else field")
t=t.replace("key=(r['fold'],r['config']['method'],r['config']['origin'],r['config']['fields'])","key=(r['fold'],r['config']['method'],r['config']['origin'],r['config']['fields'],r['config'].get('coordinates'))")
t=t.replace("mapped=complete.mapped(d['fit_x']) if mod is rank else d['fit_x']","mapped=complete.mapped(d['fit_x']) if hasattr(complete,'mapped') else d['fit_x']")
t=t.replace("if mod is rank:complete.inner.decoder=r['config']['decoder']","if hasattr(complete,'inner'):complete.inner.decoder=r['config']['decoder']")
t=t.replace("model.mapped(d['fit_x']) if r['config']['method']=='rank_field_posterior' else d['fit_x']","model.mapped(d['fit_x']) if hasattr(model,'mapped') else d['fit_x']")
t=t.replace("maximum_partial_sum_error=max((e['partial_sum_max_error'] for e in events),default=0.),","maximum_partial_sum_error=max((e['partial_sum_max_error'] for e in events),default=0.),\n                latent_L1_motion=sum(e.get('latent_L1_mean_change',0.) for e in events),\n                sigma_absolute_motion=sum(e.get('sigma_absolute_change',0.) for e in events),")
start=t.index("names=['F_time_uniform'")
end=t.index("replay = read(phase/'POLICY_REPLAY.json')",start)
t=t[:start]+'''names=['F_time_uniform','F_direct_uniform','R_time_uniform','R_direct_uniform']+[c['id'] for c in quantile.recommended_configs()]
for fold in ('dev0','dev1','dev2'):
    for current,old,priorphase in [('T_magnitude_time','P_magnitude_time','score_supervision_v6'),('T_magnitude_dual','P_magnitude_dual','score_supervision_v6')]+[(n,n,'shared_origin_v22' if n.startswith('F_') else 'rank_origin_v23') for n in names[:4]]:
        a=phase/'results'/f'inner_{current}_{fold}';b=ROOT/priorphase/'results'/f'inner_{old}_{fold}'
        pa=dict(np.load(a/'prediction.npz',allow_pickle=False));pb=dict(np.load(b/'prediction.npz',allow_pickle=False))
        if not np.array_equal(pa['prediction'],pb['prediction']) or not np.array_equal(pa['query_ids'],pb['query_ids']) or read(a/'RESULT.json')['steps']!=read(b/'RESULT.json')['steps'] or read(a/'CURVES.json')!=read(b/'CURVES.json'):
            raise ValueError('Actual historical control drift')
        if current.startswith(('F_','R_')) and read(a/'STAGES.json')!=read(b/'STAGES.json'):raise ValueError('Actual Gaussian full events')
        controls.append(dict(current=a.name,actual_prior=b.name,actual_phase=priorphase,predictions_IDs_steps_full_curves_exact=True))
    qmean=complete_models[f'inner_Q_time_rank_{fold}'];qlast=complete_models[f'inner_Q_time_last_{fold}'];qmedian=complete_models[f'inner_Q_time_median_{fold}']
    if len({m.chains[0].bank_sha256 for m in (qmean,qlast,qmedian)})!=1 or len({m.chains[0].burn_state_sha256 for m in (qmean,qlast,qmedian)})!=1:raise ValueError('Actual three Laplace decoders same bank')
    rows={r['role']:r for r in outer['rows'] if r['fold']==fold}
    cv={n:read(phase/'results'/f'inner_{n}_{fold}'/'CURVES.json') for n in names}
    def delta(left,right,split):return cv[left][-1][split]['score']-cv[right][-1][split]['score']
    paired.append(dict(fold=fold,same_actual_rank_Laplace_bank_three_decoders=True,Gaussian_Laplace_same_actual_burn_claimed=False,
        completed_Laplace_minus_Gaussian_raw_Time_FIT=delta('Q_time_raw','F_time_uniform','training'),
        completed_Laplace_minus_Gaussian_raw_Time_inner=delta('Q_time_raw','F_time_uniform','selection'),
        completed_Laplace_minus_Gaussian_rank_Time_FIT=delta('Q_time_rank','R_time_uniform','training'),
        completed_Laplace_minus_Gaussian_rank_Time_inner=delta('Q_time_rank','R_time_uniform','selection'),
        completed_Laplace_minus_Gaussian_rank_direct_FIT=delta('Q_direct_rank','R_direct_uniform','training'),
        completed_Laplace_minus_Gaussian_rank_direct_inner=delta('Q_direct_rank','R_direct_uniform','selection'),
        completed_Laplace_mean_minus_last_inner=delta('Q_time_rank','Q_time_last','selection'),
        completed_Laplace_median_minus_mean_inner=delta('Q_time_median','Q_time_rank','selection'),
        full_Laplace_diagnostics=cv['Q_time_rank'][-1]['diagnostics'],
        completed_FIT={n:cv[n][-1]['training']['score'] for n in names},
        completed_inner={n:cv[n][-1]['selection']['score'] for n in names},selected_steps={n:rows[n]['steps'] for n in names},
        deltas_vs_actual_strong_parent={n:rows[n]['delta_vs_actual_previous_winner'] for n in names}))
''' +t[end:]
t=t.replace("private_model_tree_leaf_bandwidth_weights_not_copied=True","private_model_tree_leaf_bandwidth_weights_not_copied=True,private_FIT_row_latents_not_copied=True")
t=t.replace("evidence.append(dict(id=r['id']","print('audited '+r['id'],flush=True)\n    evidence.append(dict(id=r['id']")
p.write_text(t,encoding='utf8');compile(t,str(p),'exec');print(p)
