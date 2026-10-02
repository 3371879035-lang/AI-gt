"""Prepare full source-bound audits of frozen rank chains without reselection."""
from common import ROOT
p=ROOT/'audit_rank_v23.py'
if p.exists():raise FileExistsError('Independent audit already exists')
t=(ROOT/'audit_shared_v22.py').read_text(encoding='utf8')
t=t.replace('import importlib\n','import os\nfor key in (\'OMP_NUM_THREADS\',\'MKL_NUM_THREADS\',\'OPENBLAS_NUM_THREADS\',\'NUMEXPR_NUM_THREADS\'):os.environ[key]=\'1\'\nimport copy\nimport importlib\n')
t=t.replace('from scipy.special import ndtr','from scipy.special import ndtr\nfrom threadpoolctl import threadpool_limits\nTHREAD_LIMIT=threadpool_limits(1)')
t=t.replace("phase = ROOT/'shared_origin_v22'","phase = ROOT/'rank_origin_v23'")
t=t.replace('actual_soft_V21_three_full_trajectories_exact','actual_raw_V22_nine_full_trajectories_exact')
t=t.replace("hard = importlib.import_module('posterior_model')","hard = importlib.import_module('posterior_model'); rank = importlib.import_module('rank_model')")
t=t.replace("('soft_posterior_trees','shared_field_posterior')","('shared_field_posterior','rank_field_posterior')")
anchor="    model = pickle.loads((out/'model.pkl').read_bytes())\n"
addition="""    if r['config']['method']=='rank_field_posterior':
        expected_map=rank.RankMap(d['fit_x'][:,:22])
        if model.rank_map.sha256!=expected_map.sha256 or rank.digest(model.rank_map.columns)!=expected_map.sha256:
            raise ValueError('Frozen coordinate map differs from own FIT-only features')
        for row in read(out/'CURVES.json'):
            if row['FIT_rank_map_sha256']!=expected_map.sha256:raise ValueError('Map provenance changed')
        raw_geom=field.FieldGeometry(d['fit_x'][:,:22],model.inner.settings['max_depth'],model.inner.settings['min_leaf'],model.inner.settings['cut_count'])
        rank_geom=field.FieldGeometry(model.mapped(d['fit_x'])[:,:22],model.inner.settings['max_depth'],model.inner.settings['min_leaf'],model.inner.settings['cut_count'])
        if not np.array_equal(raw_geom.masks,rank_geom.masks):raise ValueError('Actual hard FIT cells differ')
"""
if anchor not in t:raise ValueError('Model audit anchor')
t=t.replace(anchor,anchor+addition)
start=t.index("            mod = field if r['config']['method']")
end=t.index('            reconstructed = ',start)
t=t[:start]+'''            mod = rank if r['config']['method']=='rank_field_posterior' else field
            key=(r['fold'],r['config']['method'],r['config']['origin'],r['config']['fields'])
            if key not in cache:
                complete=mod.create(r['config']);complete.fit(d['fit_x'],d['fit_y'],fixed=1,seed=job['seed'])
                mapped=complete.mapped(d['fit_x']) if mod is rank else d['fit_x']
                for c in complete.chains:check_soft_bank(c,mapped)
                cache[key]=complete
            complete=copy.deepcopy(cache[key])
            if mod is rank:complete.inner.decoder=r['config']['decoder']
            else:complete.decoder=r['config']['decoder']
''' +t[end:]
t=t.replace("for c in model.chains: check_soft_bank(c, d['fit_x'])","for c in model.chains: check_soft_bank(c, model.mapped(d['fit_x']) if r['config']['method']=='rank_field_posterior' else d['fit_x'])")
start=t.index("names = ['S_time_fixed']")
end=t.index("replay = read(phase/'POLICY_REPLAY.json')",start)
t=t[:start]+'''names=['F_time_uniform','F_time_shared','F_direct_uniform']+[c['id'] for c in rank.recommended_configs()]
for fold in ('dev0','dev1','dev2'):
    control_pairs=[('T_magnitude_time','P_magnitude_time'),('T_magnitude_dual','P_magnitude_dual')]+[(n,n) for n in names[:3]]
    for current,old in control_pairs:
        a=phase/'results'/f'inner_{current}_{fold}'
        b=ROOT/('shared_origin_v22' if current.startswith('F_') else 'score_supervision_v6')/'results'/f'inner_{old}_{fold}'
        pa=dict(np.load(a/'prediction.npz',allow_pickle=False));pb=dict(np.load(b/'prediction.npz',allow_pickle=False))
        if not np.array_equal(pa['prediction'],pb['prediction']) or not np.array_equal(pa['query_ids'],pb['query_ids']) or read(a/'RESULT.json')['steps']!=read(b/'RESULT.json')['steps'] or read(a/'CURVES.json')!=read(b/'CURVES.json'):
            raise ValueError('Actual historical control drift')
        if current.startswith('F_') and read(a/'STAGES.json')!=read(b/'STAGES.json'):raise ValueError('Actual raw full events')
        controls.append(dict(current=a.name,actual_prior=b.name,predictions_IDs_steps_full_curves_exact=True))
    a=complete_models[f'inner_R_time_shared_{fold}'];b=complete_models[f'inner_R_time_last_{fold}'];u=complete_models[f'inner_R_time_uniform_{fold}']
    da=complete_models[f'inner_R_direct_shared_{fold}'];du=complete_models[f'inner_R_direct_uniform_{fold}']
    if a.chains[0].bank_sha256!=b.chains[0].bank_sha256:raise ValueError('Actual rank shared bank mean/last')
    burn=a.chains[0].settings['burn']
    for ca,cb in [(a.chains[0],u.chains[0])]+list(zip(da.chains,du.chains)):
        if ca.burn_state_sha256!=cb.burn_state_sha256 or ca.trajectory[:burn]!=cb.trajectory[:burn]:raise ValueError('Actual rank uniform/shared burn')
    rows={r['role']:r for r in outer['rows'] if r['fold']==fold}
    cv={n:read(phase/'results'/f'inner_{n}_{fold}'/'CURVES.json') for n in names}
    def delta(left,right,split):return cv[left][-1][split]['score']-cv[right][-1][split]['score']
    paired.append(dict(fold=fold,same_actual_learned_bank_mean_last=True,same_actual_rank_uniform_field_burn_Time_and_dual=True,
        raw_rank_same_actual_burn_claimed=False,
        completed_rank_minus_raw_uniform_Time_FIT=delta('R_time_uniform','F_time_uniform','training'),
        completed_rank_minus_raw_uniform_Time_inner=delta('R_time_uniform','F_time_uniform','selection'),
        completed_rank_minus_raw_shared_Time_FIT=delta('R_time_shared','F_time_shared','training'),
        completed_rank_minus_raw_shared_Time_inner=delta('R_time_shared','F_time_shared','selection'),
        completed_rank_minus_raw_uniform_direct_FIT=delta('R_direct_uniform','F_direct_uniform','training'),
        completed_rank_minus_raw_uniform_direct_inner=delta('R_direct_uniform','F_direct_uniform','selection'),
        completed_rank_shared_minus_uniform_Time_inner=delta('R_time_shared','R_time_uniform','selection'),
        completed_rank_shared_minus_uniform_direct_inner=delta('R_direct_shared','R_direct_uniform','selection'),
        completed_rank_mean_minus_last_inner=delta('R_time_shared','R_time_last','selection'),
        full_shared_diagnostics=cv['R_time_shared'][-1]['diagnostics'],
        completed_FIT={n:cv[n][-1]['training']['score'] for n in names},
        completed_inner={n:cv[n][-1]['selection']['score'] for n in names},
        selected_steps={n:rows[n]['steps'] for n in names},
        deltas_vs_actual_strong_parent={n:rows[n]['delta_vs_actual_previous_winner'] for n in names}))
''' +t[end:]
p.write_text(t,encoding='utf8');compile(t,str(p),'exec');print(str(p))
