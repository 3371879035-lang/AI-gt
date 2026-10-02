"""Prepare independent all-artifact and nine fixed trajectory audit."""
from pathlib import Path
ROOT=Path(__file__).resolve().parent
dest=ROOT/'audit_correction_jacobian_v44.py'
if dest.exists():raise FileExistsError('Audit source already exists')
t=(ROOT/'audit_hidden_edge_v43.py').read_text(encoding='utf8')
t=t.replace("PHASE=ROOT/'hidden_edge_origin_v43'", "PHASE=ROOT/'correction_risk_origin_v44'")
t=t.replace("importlib.import_module('edge_model');", "importlib.import_module('edge_model');importlib.import_module('risk_model');")
t=t.replace("'factor_adaptation','hidden_edge'", "'factor_adaptation','hidden_edge','correction_risk'")
insertion='''        if r['config']['method']=='correction_risk':
            selected_stats=m.statistics()
            if selected_stats!=chosen['adaptation'] or not selected_stats['original_parameters_frozen']:raise ValueError('Selected risk parameter state differs')
            if m.jacobian_summary(data['fit_x'][:,:22])!=chosen['FIT_correction_Jacobian']:raise ValueError('Selected FIT derivative risk differs')
            center=torch.tensor(data['fit_x'][:,:21].mean(0),dtype=torch.float64)
            scale=torch.tensor(np.maximum(data['fit_x'][:,:21].std(0),1e-12),dtype=torch.float64)
            if not torch.equal(center,m.FIT_center) or not torch.equal(scale,m.FIT_scale) or m.unit!=float(data['fit_y'][:,1].mean()):raise ValueError('FIT-only risk coordinate/unit differs')
            for learned,checkpoint in zip(m.models,cap['experts']):
                for key,value in checkpoint['state_dict'].items():
                    raw=learned.log_center if key=='log_center' else learned.params[key.replace('.','__')]
                    if not torch.equal(raw.detach(),value):raise ValueError('Frozen original risk tensor differs')
                if m.parameter_class=='affine':
                    for layer in range(learned.depth-1):
                        if not torch.equal(learned.updates[str(layer)].base,checkpoint['state_dict'][f'backbone.weights.{layer}']):raise ValueError('Frozen affine base differs')
                else:
                    from edge_model import SplineExpert
                    actual_map=SplineExpert(checkpoint,m.parameter_class,data['fit_x'][:,:22])
                    for key in ('lo','span','constant','projection'):
                        if not torch.equal(getattr(actual_map.coords,key),getattr(learned.coords,key)):raise ValueError('FIT-only spline map differs')
            trained_steps=r['config']['max_steps'] if r['stage']=='inner' else r['steps']
            if len(stages)!=int(trained_steps)*int(np.ceil(len(data['fit_x'])/256)) or any(not e['original_base_gradients_absent'] or not e['reference_input_derivative_preserved'] or not e['category_derivative_excluded'] for e in stages):raise ValueError('FIT risk exposure/gradient protocol differs')
            before={k:v.clone() for k,v in m.models.state_dict().items()}
            m.predict(data['query_x'])
            if any(not torch.equal(v,m.models.state_dict()[k]) for k,v in before.items()):raise ValueError('Query changed risk parameters')
            if r['id'] in expected:
                fresh=create(r['config']);fresh.bind_context(job['context'],job['context_sha256'])
                h=fresh.fit(data['fit_x'],data['fit_y'],selection=(data['query_x'],data['selection_y']),seed=job['seed'])
                if h['curves']!=curves or h['stages']!=stages or h['steps']!=r['steps']:raise ValueError('Complete FIT risk replay differs')
                for key,value in fresh.models.state_dict().items():
                    if not torch.equal(value,m.models.state_dict()[key]):raise ValueError('Replay selected risk tensors differ')
                if not torch.equal(fresh.FIT_center,m.FIT_center) or not torch.equal(fresh.FIT_scale,m.FIT_scale):raise ValueError('Replay FIT coordinates differ')
                if not np.array_equal(fresh.predict(data['query_x']),pred['prediction']):raise ValueError('Replay risk inference differs')
                rebuild.append(dict(job=r['id'],complete_FIT_curve_events_parameter_and_coordinate_state_prediction_exact=True))
            if r['stage']=='inner':
                curves_review.append(dict(job=r['id'],parameter_class=m.parameter_class,selected=chosen,first=curves[0],last=curves[-1],
                    complete_curve_sha256=r['curves_sha256'],selected_FIT_derivative_risk_recomputed=True,private_states_not_copied=True))
'''
t=t.replace("        evidence.append(dict(job=r['id']",insertion+"        evidence.append(dict(job=r['id']")
t=t.replace('all_selected_hidden_edges_maps_and_frozen_original_tensors_checked=True','all_selected_correction_risk_coordinates_maps_and_frozen_originals_checked=True')
compile(t,str(dest),'exec');dest.write_text(t,encoding='utf8')
print(str(dest))
