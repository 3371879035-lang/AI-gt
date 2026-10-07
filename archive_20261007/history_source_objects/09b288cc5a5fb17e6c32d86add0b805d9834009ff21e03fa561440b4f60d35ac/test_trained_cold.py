import pathlib,json,sys,subprocess,numpy as np
O=pathlib.Path(__file__).resolve().parent;sys.path.insert(0,str(O));from full19_decoder import Full19Model
with np.load(O/'data/dataset.npz') as z:X=z['X']
a=json.loads((O/'data/warm_experts/dev0/manifest.json').read_text())['refit'];reports=[]
for arm in ['frozen_function','block_diagonal','cross_hidden']:
 root=O/'artifacts'/('bounded_'+arm);out=root/'cold_prediction.npy';subprocess.run([r'D:\python\python.exe','-X','utf8','-B',str(O/'test_cold_load.py'),str(root/'model.pt'),'dev0','refit',str(out)],check=True)
 with np.load(root/'predictions.npz') as z:pred=z['pred']
 cold=np.load(out);err=float(abs(pred-cold).max());assert err<1e-10
 m=Full19Model.load(root/'model.pt');d=m.diagnostics();assert all(not p.requires_grad for e in m.net.experts for p in e.parameters())
 if arm=='block_diagonal':assert d['offdiagonal_norm']==0
 if arm=='cross_hidden':assert d['offdiagonal_norm']>0
 reports.append(dict(arm=arm,cold_max_abs=err,cold_bitwise_equal=bool(np.array_equal(pred,cold)),cold_tolerance=1e-10,diagnostics=d))
(O/'TRAINED_COLD_LOAD_TEST.json').write_text(json.dumps(reports,indent=2)+'\n','utf-8');print(json.dumps(reports))
