"""Prepare independent hidden-edge audit before reading any new model results."""
from pathlib import Path
ROOT=Path(__file__).resolve().parent
dest=ROOT/'audit_hidden_edge_v43.py'
if dest.exists():raise FileExistsError('Audit already prepared')
source=(ROOT/'audit_factor_adaptation_v41.py').read_text(encoding='utf8')
source=source.replace("PHASE=ROOT/'factor_origin_v41'", "PHASE=ROOT/'hidden_edge_origin_v43'")
source=source.replace("('warm_t2','factor_adaptation')", "('warm_t2','factor_adaptation','hidden_edge')")
source=source.replace("importlib.import_module('factor_model');", "importlib.import_module('factor_model');importlib.import_module('edge_model');")
anchor="        evidence.append(dict(job=r['id']"
if anchor not in source:raise ValueError('Actual audit anchor missing')
added='''        if r['config']['method']=='hidden_edge':
            from edge_model import SplineExpert
            selected_stats=m.statistics()
            if selected_stats!=chosen['adaptation'] or not selected_stats['original_parameters_frozen']:
                raise ValueError('Selected nonlinear edge statistics/base differs')
            if selected_stats['FIT_float64_constant_linear_projection_residual']>1e-8 or selected_stats['FIT_float32_forward_projection_residual']>1e-5:
                raise ValueError('Selected finite projection invalid')
            for learned,checkpoint in zip(m.models,cap['experts']):
                for key,value in checkpoint['state_dict'].items():
                    now=learned.log_center if key=='log_center' else learned.params[key.replace('.','__')]
                    if not torch.equal(now.detach(),value):raise ValueError('Frozen original nonlinear-edge base changed')
                fresh_map=SplineExpert(checkpoint,r['config']['edge_mode'],data['fit_x'][:,:22])
                for key in ('lo','span','constant','projection'):
                    if not torch.equal(getattr(fresh_map.coords,key),getattr(learned.coords,key)):
                        raise ValueError('Actual FIT-only hidden map reconstruction differs')
            trained_steps=r['config']['max_steps'] if r['stage']=='inner' else r['steps']
            if len(stages)!=int(trained_steps)*int(np.ceil(len(data['fit_x'])/256)) or any(not event['original_base_gradients_absent'] for event in stages):
                raise ValueError('Nonlinear edge FIT exposure/frozen-gradient protocol invalid')
            tensors={key:value.clone() for key,value in m.models.state_dict().items()}
            map_states=[{key:getattr(net.coords,key).clone() for key in ('lo','span','constant','projection')} for net in m.models]
            m.predict(data['query_x'])
            if any(not torch.equal(value,m.models.state_dict()[key]) for key,value in tensors.items()):raise ValueError('Query modifies nonlinear edge tensors')
            for net,stored in zip(m.models,map_states):
                if any(not torch.equal(value,getattr(net.coords,key)) for key,value in stored.items()):raise ValueError('Query modifies fixed FIT map')
            if r['id'] in expected:
                fresh=create(r['config']);fresh.bind_context(job['context'],job['context_sha256'])
                h=fresh.fit(data['fit_x'],data['fit_y'],selection=(data['query_x'],data['selection_y']),seed=job['seed'])
                if h['curves']!=curves or h['stages']!=stages or h['steps']!=r['steps']:raise ValueError('Fixed complete nonlinear FIT replay differs')
                for key,value in fresh.models.state_dict().items():
                    if not torch.equal(value,m.models.state_dict()[key]):raise ValueError('Replay nonlinear edge final tensors differ')
                for a,b in zip(fresh.models,m.models):
                    for key in ('lo','span','constant','projection'):
                        if not torch.equal(getattr(a.coords,key),getattr(b.coords,key)):raise ValueError('Replay fixed FIT coordinate state differs')
                if not np.array_equal(fresh.predict(data['query_x']),pred['prediction']):raise ValueError('Replay nonlinear inference differs')
                rebuild.append(dict(job=r['id'],full_FIT_curves_events_original_edge_tensors_maps_prediction_exact=True))
            if r['stage']=='inner':
                curves_review.append(dict(job=r['id'],mode=r['config']['edge_mode'],selected=chosen,first=curves[0],last=curves[-1],
                    complete_curve_sha256=r['curves_sha256'],selected_coefficients_and_frozen_maps_exact=True,
                    private_states_not_copied=True))
'''
source=source.replace(anchor,added+anchor)
source=source.replace('all_selected_hidden_factors_and_frozen_original_tensors_checked', 'all_selected_hidden_edges_maps_and_frozen_original_tensors_checked')
dest.write_text(source,encoding='utf8');compile(source,str(dest),'exec')
print('Independent hidden-edge audit prepared; no audit launched')
