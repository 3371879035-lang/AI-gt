"""Measure existing FIT information flow without gradients, optimization or labels outside FIT."""
import copy,pickle
from diagnose_deep import *
from column_runtime import Net

def tensor_summary(t):
    a=t.detach().cpu().numpy()
    if a.ndim==3 and a.shape[0]==1:a=a[0]
    a=a.reshape(len(a),-1)
    return dict(rows=len(a),width=a.shape[1],between_row_std_RMS=float(np.sqrt(np.mean(np.var(a,axis=0)))),within_feature_RMS=float(np.sqrt(np.mean(a*a))),min=float(a.min()),max=float(a.max()),negative_fraction=float(np.mean(a<0)))

def trace(net,model):
    captured={};handles=[]
    for name in ('numeric','row_norm','icl_blocks.0','icl_blocks.1','head.0','head.1','head.2','head.3'):
        module=dict(net.named_modules())[name]
        def hook(mod,inputs,outputs,name=name):
            t=outputs[0] if isinstance(outputs,tuple) else outputs
            if (t.ndim==3 and t.shape[:2]==(1,32)) or (t.shape[0]==32):captured[name]=tensor_summary(t)
        handles.append(module.register_forward_hook(hook))
    net.eval();q=np.arange(32);s=np.arange(32,128)
    with torch.no_grad():v,_,_=net(model.memory_z[q],model.memory_cat[q],model.memory_z[s],model.memory_cat[s],model.memory_target[s],model.config['mechanism'])
    for h in handles:h.remove()
    captured['output']=tensor_summary(v)
    return captured

def main():
    offline();p=psutil.Process()
    write(OUT/'LATENT_DIAGNOSTIC_DRIVER.json',dict(pid=p.pid,created=p.create_time(),exe=p.exe(),cmdline=p.cmdline(),source_sha256=sha(__file__),optimizer_called=False,outer_truth_read=False))
    rows=[]
    for mechanism in ('row_only','induced_column','query_scaling_pc'):
        for fold in ('dev0','dev1','dev2'):
            path=BASE/'orchestration/deep_run/results'/f'inner_D_time_{mechanism}_{fold}__to14336'
            r=read(path/'RESULT.json');pk=pickle.loads((path/'checkpoint.pkl').read_bytes());m=pk['model']
            before=state_hash(m.net.state_dict());latest=trace(m.net,m)
            # Recreate only original randomly initialized tensors, not training.
            rng=torch.get_rng_state();torch.manual_seed(m.seed)
            initial_net=Net(len(m.pre.categories),1);torch.set_rng_state(rng)
            assert state_hash(initial_net.state_dict())==m.initial_parameter_sha256
            initial=trace(initial_net,m)
            selected_net=copy.deepcopy(m.net);selected_net.load_state_dict(m.selected_state)
            selected=trace(selected_net,m)
            m_selected=copy.copy(m);m_selected.net=selected_net
            with torch.no_grad():sv=m_selected.fit_values().numpy()
            sp=m_selected.decode(m_selected.memory_x,sv)
            head=dict((n,dict(norm=float(p.detach().norm()),max_abs=float(p.detach().abs().max()))) for n,p in m.net.named_parameters() if n.startswith('head'))
            assert before==state_hash(m.net.state_dict()) and sha(path/'checkpoint.pkl')==r['checkpoint_sha256']
            rows.append(dict(id=r['id'],checkpoint_sha256=r['checkpoint_sha256'],selected_steps=r['selected_steps'],latest_layers=latest,initial_layers=initial,selected_layers=selected,latest_head_parameter_norms=head,selected_correction_stats=stats(sv),selected_fixed_FIT=metric(m.memory_y,sp)))
    teacher=[]
    for fold in ('dev0','dev1','dev2'):
        p=Path('D:/AI+钢铁/research/context_dream_20261001/data/parents')/fold/'metadata.json'
        d=read(p)
        teacher.append(dict(fold=fold,metadata_path=str(p),metadata_sha256=sha(p),parent_recipe_hash=d['parent_recipe_hash'],selection_B_labels_enter_selection_A_parent=d['selection_B_labels_enter_selection_A_parent'],
            traces=[dict(stage=t['stage'],fit_rows=len(t['fit_idx']),eval_rows=len(t['eval_idx']),**{k:v for k,v in t['detail'].items() if k in ('kind','identity','prediction_sha256','models_manifest_sha256','fit_labels_only','query_target_fields','fitted_full_data_model_loaded')}) for t in d['fit_trace'] if t['stage'].startswith('selection')]))
    write(OUT/'LATENT_ENGINEERING.json',dict(jobs=rows,teacher_scope=teacher,no_optimizer_or_advance_or_outer_truth=True,source_sha256=sha(__file__),interpretation='Initial-vs-latest representation variation diagnoses actual information loss; it does not identify an independently randomized cause.'))
    print('LATENT_ENGINEERING completed',flush=True)
if __name__=='__main__':main()
