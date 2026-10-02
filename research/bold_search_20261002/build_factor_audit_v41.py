"""Adapt the independent artifact audit to hidden-matrix factor states."""
from pathlib import Path
ROOT=Path(__file__).resolve().parent
dest=ROOT/'audit_factor_adaptation_v41.py'
if dest.exists():raise FileExistsError('Audit source already exists')
source=(ROOT/'audit_group_risk_v40.py').read_text(encoding='utf8')
source=source.replace("PHASE=ROOT/'group_risk_origin_v40'","PHASE=ROOT/'factor_origin_v41'")
source=source.replace("from primitives import fit_groups","from primitives import FieldMatrixUpdate")
source=source.replace("importlib.import_module('group_model')","importlib.import_module('factor_model')")
source=source.replace("('warm_t2','group_risk')","('warm_t2','factor_adaptation')")
left=source.index("        if r['config']['method']=='group_risk':")
right=source.index('        evidence.append(',left)
replacement='''        if r['config']['method']=='factor_adaptation':
            selected_stats=m.statistics()
            if selected_stats!=chosen['adaptation']:raise ValueError('Selected hidden factor statistics differ')
            if not selected_stats['original_parameters_frozen']:raise ValueError('Original parameter is trainable')
            if m.mode!='full_delta' and selected_stats['maximum_actual_delta_rank']>2:raise ValueError('Rank bound violated')
            for learned,checkpoint in zip(m.models,cap['experts']):
                for key,value in checkpoint['state_dict'].items():
                    raw=learned.log_center if key=='log_center' else learned.params[key.replace('.','__')]
                    if not torch.equal(raw.detach(),value):raise ValueError('Original neural tensor changed')
                    if key.startswith('backbone.weights.'):
                        update=learned.updates[key.rsplit('.',1)[-1]]
                        if not torch.equal(update.base,value):raise ValueError('Frozen matrix base changed')
                        if m.mode=='fixed_factor' and (update.A.requires_grad or not torch.equal(update.A.detach(),update.initial_A)):raise ValueError('Fixed A moved')
            trained_steps=r['config']['max_steps'] if r['stage']=='inner' else r['steps']
            if len(stages)!=int(trained_steps)*int(np.ceil(len(data['fit_x'])/256)) or any(not event['original_base_gradients_absent'] for event in stages):raise ValueError('Hidden-update exposure/gradient protocol invalid')
            before={key:value.clone() for key,value in m.models.state_dict().items()}
            m.predict(data['query_x'])
            if any(not torch.equal(value,m.models.state_dict()[key]) for key,value in before.items()):raise ValueError('Query inference modified private state')
            if r['id'] in expected:
                fresh=create(r['config']);fresh.bind_context(job['context'],job['context_sha256'])
                h=fresh.fit(data['fit_x'],data['fit_y'],selection=(data['query_x'],data['selection_y']),seed=job['seed'])
                if h['curves']!=curves or h['stages']!=stages or h['steps']!=r['steps']:raise ValueError('Fixed complete FIT replay differs')
                for key,value in fresh.models.state_dict().items():
                    if not torch.equal(value,m.models.state_dict()[key]):raise ValueError('Fixed replay final tensors differ')
                if not np.array_equal(fresh.predict(data['query_x']),pred['prediction']):raise ValueError('Replay inference differs')
                rebuild.append(dict(job=r['id'],full_FIT_curves_events_all_original_and_factor_tensors_prediction_exact=True))
            if r['stage']=='inner':
                curves_review.append(dict(job=r['id'],mode=r['config']['update_mode'],selected=chosen,first=curves[0],last=curves[-1],
                    complete_curve_sha256=r['curves_sha256'],selected_factor_and_frozen_original_states_exact=True,
                    private_states_not_copied=True))
'''
source=source[:left]+replacement+source[right:]
source=source.replace('all_selected_FIT_group_risk_states_checked','all_selected_hidden_factors_and_frozen_original_tensors_checked')
dest.write_text(source,encoding='utf8');compile(source,str(dest),'exec')
print('Independent factor audit source ready; no audit launched')
