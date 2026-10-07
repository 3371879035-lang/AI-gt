"""Existing direct branch is an interface contrast, not a new randomized experiment."""
from inspect_latents import *

def main():
    offline();rows=[]
    for fold in ('dev0','dev1','dev2'):
        path=BASE/'orchestration/deep_run/results'/f'inner_D_direct_row_only_{fold}__to14336'
        r=read(path/'RESULT.json');assert r['stage']=='inner'
        assert sha(path/'checkpoint.pkl')==r['checkpoint_sha256']
        pk=pickle.loads((path/'checkpoint.pkl').read_bytes());m=pk['model'];before=state_hash(m.net.state_dict())
        layers=trace(m.net,m)
        m.net.train();q=np.arange(32);s=np.arange(32,128);v,aux,_=m.episode(q,s)
        mae=(v-m.training_target[q]).abs().mean();grads,_=grad_report(m.net,mae)
        m.net.eval()
        with torch.no_grad():fv=m.fit_values().numpy()
        assert state_hash(m.net.state_dict())==before
        cur=read(path/'CURVES.json')
        rows.append(dict(id=r['id'],checkpoint_sha256=r['checkpoint_sha256'],source_hashes=r['sources'],initial_training=cur[0]['training'],latest_training=r['latest_fit_metrics'],selected_inner=r['metrics'],latest_layers=layers,FIT_query_gradient_norms=grads,prediction_time_normalized_std=float(fv[:,1].std()),target_time_normalized_std=float(m.training_target[:,1].std()),auxiliary=float(aux.detach()),unit=m.unit.tolist()))
    write(OUT/'DIRECT_INTERFACE_CONTRAST.json',dict(records=rows,optimizer_called=False,outer_truth_read=False,interpretation='Direct dual uses same raw22 token/context topology but two-output absolute-target risk. It proves this implementation can reduce FIT risk; different output dimension and dual supervision prevent attributing all contrast solely to residual target.'))
    print('DIRECT interface contrast completed',flush=True)
if __name__=='__main__':main()
