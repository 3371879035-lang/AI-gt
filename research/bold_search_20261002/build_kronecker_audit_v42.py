"""Prepare an independent selected-state/metric audit, without launching it."""
from pathlib import Path
ROOT=Path(__file__).resolve().parent;dest=ROOT/'audit_kronecker_gradient_v42.py'
if dest.exists():raise FileExistsError('Audit source already prepared')
source=(ROOT/'audit_factor_adaptation_v41.py').read_text(encoding='utf8')
source=source.replace("PHASE=ROOT/'factor_origin_v41'","PHASE=ROOT/'kronecker_origin_v42'")
source=source.replace("('warm_t2','factor_adaptation')","('warm_t2','factor_adaptation','kronecker_gradient')")
source=source.replace("importlib.import_module('factor_model');", "importlib.import_module('factor_model');importlib.import_module('gradient_model');")
source=source.replace("if r['config']['method']=='factor_adaptation':", "if r['config']['method'] in ('factor_adaptation','kronecker_gradient'):")
source=source.replace("            if r['id'] in expected:", """            new_metric=r['config']['method']=='kronecker_gradient'
            if new_metric:
                metric_state=m.matrix_optimizer.state_dict()
                expected_selected_exposure=int(r['steps'])*int(np.ceil(len(data['fit_x'])/256))
                if any(s['steps']!=expected_selected_exposure for s in metric_state):raise ValueError('Selected matrix metric counters differ')
                m.predict(data['query_x'])
                for a,b in zip(metric_state,m.matrix_optimizer.state_dict()):
                    for key in a:
                        if torch.is_tensor(a[key]) and not torch.equal(a[key],b[key]):raise ValueError('Query modifies matrix metric')
                        if not torch.is_tensor(a[key]) and a[key]!=b[key]:raise ValueError('Query modifies metric metadata')
                if selected_stats['gradient_metric']['spectral_root_max_residual']>1e-5:raise ValueError('Selected root residual invalid')
                if m.optimizer_mode=='grafted' and any(e['matrix_update']['max_graft_norm_relative_error']>1e-5 for e in stages):raise ValueError('Per-field graft norm invalid')
            if r['id'] in expected:""")
source=source.replace("                if not np.array_equal(fresh.predict(data['query_x']),pred['prediction']):raise ValueError('Replay inference differs')", """                for a,b in zip(fresh.matrix_optimizer.state_dict(),m.matrix_optimizer.state_dict()):
                    for key in a:
                        if torch.is_tensor(a[key]) and not torch.equal(a[key],b[key]):raise ValueError('Replay selected metric tensor differs')
                        if not torch.is_tensor(a[key]) and a[key]!=b[key]:raise ValueError('Replay selected metric metadata differs')
                if not np.array_equal(fresh.predict(data['query_x']),pred['prediction']):raise ValueError('Replay inference differs')""")
source=source.replace("            if r['stage']=='inner':\n                curves_review.append(dict(job=r['id'],mode=r['config']['update_mode']", "            if r['stage']=='inner' and new_metric:\n                curves_review.append(dict(job=r['id'],mode=r['config']['optimizer_mode']")
source=source.replace('full_FIT_curves_events_all_original_and_factor_tensors_prediction_exact','full_FIT_curves_events_hidden_deltas_selected_metric_states_prediction_exact')
source=source.replace('all_selected_hidden_factors_and_frozen_original_tensors_checked','all_selected_matrix_metric_states_and_frozen_original_tensors_checked')
dest.write_text(source,encoding='utf8');compile(source,str(dest),'exec')
print('Independent matrix-gradient audit ready; no audit launched')
