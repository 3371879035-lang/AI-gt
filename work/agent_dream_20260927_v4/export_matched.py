"""Save matched comparisons so archived scores do not depend on ignored local caches."""
import importlib.util
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('_matched_summary',HERE/'summarize.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)


def main():
    sys.path.insert(0,str(m.WORK/'v20y_final_20260926'));import core
    data=core.read_train(m.WORK/'v20y_final_20260926/data')
    stages={**m.STAGES,'r19b':'structural_dream_20260927_r19b_oof_mix'}
    for stage,folder in stages.items():
        report=m.read(HERE/f'{stage.upper()}_RESULTS.json');pooled={}
        for fold in ('dev0','dev1'):
            run=m.WORK/folder/'runs'/fold;p=m.read(run/'PROTOCOL.json')
            cache=Path(p['fold']['path'])
            if m.sha(cache)!=p['fold']['sha256']:raise ValueError('Historical cache changed')
            a=np.load(cache);tr,va=a['train'],a['valid']
            if tr.tolist()!=p['fold']['train'] or va.tolist()!=p['fold']['valid']:raise ValueError('Rows changed')
            def raw(name):
                j=run/'jobs'/name;z=m.read(j/'result.json')
                if m.sha(j/'prediction.npz')!=z['prediction_sha256']:raise ValueError('Prediction changed')
                with np.load(j/'prediction.npz') as arr:return arr['raw'].copy()
            base=m.strong(a['pred'],np.mean([raw(f'champion_expert_{seed}') for seed in (260927,260928)],0))
            arrays=dict(train=tr,valid=va,truth=data.iloc[va][['tap_iron','tap_time_len']].to_numpy(float),baseline=base)
            if stage=='r19b':arrays['oof_mix']=m.replace(base,raw('iron_oof_mix'),'iron')
            else:
                for mode in m.MODES[stage]:
                    actual=mode if stage=='r17' or mode!='constant_control' else 'constant_control'
                    candidate=np.mean([raw(f'{actual}_{seed}') for seed in ((260927,) if mode.startswith('inverse') else (260927,260928))],0)
                    arrays[mode]=candidate
            dest=HERE/'evidence'/stage/fold/'MATCHED.npz';np.savez_compressed(dest,**arrays)
            for name,value in arrays.items():
                if name not in ('train','valid'):pooled.setdefault(name,[]).append(value)
        y=np.concatenate(pooled['truth']);base=m.metric(y,np.concatenate(pooled['baseline']))
        expected=report['baseline'] if stage=='r19b' else report['pooled_baseline']
        if base!=expected:raise ValueError('Archived baseline differs')
        for key,parts in pooled.items():
            if key in ('truth','baseline'):continue
            actual=m.metric(y,np.concatenate(parts));expected=report['candidate'] if stage=='r19b' else report['pooled'][key]['metrics']['joint']
            if actual!=expected:raise ValueError(f'Archived result differs: {key}')
    print('Matched prediction archives verified against all reported pooled scores')


if __name__=='__main__':main()
