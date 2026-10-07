"""Development-only local loss slope; no weight fitting, grid or submission."""
from pathlib import Path
import importlib.util
import json
import numpy as np
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('summary',HERE/'summarize.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)

def direction(y,base,candidate):
    residual=base-y;v=candidate-base
    derivative=np.where(residual==0,np.abs(v),np.sign(residual)*v).sum(0)/y.sum(0)
    return dict(iron_loss_slope=float(derivative[0]),time_loss_slope=float(derivative[1]),
        joint_score_slope=float(-50*derivative.sum()),
        definition='Right derivative at alpha=0 of WMAPE(base + alpha*(candidate-base)); no fitted alpha')

def main():
    import sys
    sys.path.insert(0,str(m.WORK/'v20y_final_20260926'));import core
    d=core.read_train(m.WORK/'v20y_final_20260926/data');out={}
    for rn in ('r17','r18'):
        entries=[]
        for fold in ('dev0','dev1'):
            run=m.WORK/m.STAGES[rn]/'runs'/fold;p=m.read(run/'PROTOCOL.json')
            y=d.iloc[p['fold']['valid']][['tap_iron','tap_time_len']].to_numpy(float)
            mdv2=np.load(p['fold']['path'])['pred']
            raw=lambda ident:np.load(run/'jobs'/ident/'prediction.npz')['raw']
            base=m.strong(mdv2,np.mean([raw(f'champion_expert_{seed}') for seed in (260927,260928)],0))
            for mode in m.MODES[rn]:
                seeds=[260927] if mode.startswith('inverse') else [260927,260928]
                entries.append(dict(fold=fold,model=mode,**direction(y,base,np.mean([raw(f'{mode}_{seed}') for seed in seeds],0))))
        out[rn]=entries
    out['limitations']='Reused development labels. This is not a model-selection-independent confirmation. No alpha is selected. Nonnegative right loss slope rules out an improving positive convex blend for these fixed predictions on these rows only.'
    m.write(HERE/'COMPLEMENT_DIAGNOSTIC.json',out)
    print(json.dumps(out,indent=2))

if __name__=='__main__':
    y=np.array([[1.,2.]])
    assert direction(y,y,np.array([[2.,3.]]))['iron_loss_slope']==1
    main()
