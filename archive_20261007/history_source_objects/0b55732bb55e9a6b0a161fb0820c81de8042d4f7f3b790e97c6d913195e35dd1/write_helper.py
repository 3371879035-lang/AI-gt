"""Author bounded original-worker helper source; never execute it here."""
import ast,json,pathlib
H=pathlib.Path(__file__).resolve().parent;O=H.parent/'after_symbolic_topology_feedback'
p=json.loads((O/'PROPOSAL.json').read_text('utf-8'))
p.update(family='MODEL_DREAM_WHOLE_FUNCTION_GROUPSORT',arms=['unconstrained','spectral_projected'],approval_gate='reviews/WHOLE_FUNCTION_GROUPSORT_SOURCE_ROOT_REVIEW.json',history_scope='Actual adaptive-depth full curves, sampled latent penalties, recurrent-state contraction, partial Sobolev and D1 source/results; see bindings',mechanism='Three GroupSort hidden blocks with all affine weights exactly projected onto unit spectral balls versus identical unprojected graph')
p['budget']=dict(worker_fits=4,learned_model_initializations_max=4,optimizer_updates_per_fit_max=1024,optimizer_updates_total_max=4096,learning_operator_SVD_solves_max=32832,formal_authorized=False)
p['clock']=dict(maximum_epoch=1025,early_stopping=False,selection='Inner checkpoints including parent0; no inner-clock early stop',own_refit='Ownfit initialization/prep/target MAD and exact selected prefix')
p['unknown_benefit']=True;p['resources']['installed_sklearn_version_verified']='Unused'
(H/'PROPOSAL.json').write_text(json.dumps(p,indent=2,allow_nan=False)+'\n','utf-8')
s=(O/'actual_engineering/run.py').read_text('utf-8').replace('CUBIC_EDGE_FUNCTION_SOURCE_ROOT_REVIEW','WHOLE_FUNCTION_GROUPSORT_SOURCE_ROOT_REVIEW').replace('zero_edges','unconstrained').replace('learned_edges','spectral_projected')
s=s.replace('0<=epochs<=121','0<=epochs<=1025').replace("len(selected['curves'])!=122","len(selected['curves'])!=1026")
s=s.replace('learned.net.first.base.shape[0]','learned.net.layers[0].weight.shape[1]')
s=s.replace("    if arm=='unconstrained' and float(learned.net.first.coef.norm())!=0.:raise ValueError('Frozenzero spline changed')\n",'')
s=s.replace("learned_first_spline_norm=float(learned.net.first.coef.detach().norm())","learned_operator_norms=[float(torch.linalg.matrix_norm(layer.weight.detach(),ord=2)) for layer in learned.net.layers]")
s=s.replace('learned_edge_input_width','learned_input_width').replace('Actual final121 checkpoint','Actual final1025 checkpoint')
s=s.replace("summary['total_actual_epochs']>242 or summary['total_optimizer_updates']>240","summary['total_actual_epochs']>2050 or summary['total_optimizer_updates']>2048")
s=s.replace("    if selected['curves'][0]", "    write(p/'CURVES.json',dict(selection=selected['curves'],refit=final['curves']))\n    write(p/'DIAGNOSTICS.json',dict(selection=selected['diagnostics'],refit=final['diagnostics']))\n    if selected['curves'][0]")
s=s.replace("    gate()\n    write(HERE/(arm+'_COMPACT.json'),summary)","    if arm=='spectral_projected' and any(max(v['post_operator_norms'])>1+1e-10 for v in selected['curves'][1:]):raise ValueError('Projection violated')\n    summary.update(learning_operator_SVD_solves=sum(v['learning_operator_SVD_solves'] for v in d),projection_steps=sum(v['projection_steps'] for v in d),selection_cap_exhausted=selected['diagnostics']['cap_exhausted'],convergence_proved=False)\n    if summary['learning_operator_SVD_solves']>16416:raise ValueError('SVD solve cap')\n    gate()\n    write(HERE/(arm+'_COMPACT.json'),summary)")
ast.parse(s);q=H/'actual_engineering/run.py';q.parent.mkdir(exist_ok=True);q.write_text(s,'utf-8');print('Helper source authored; no execution')
