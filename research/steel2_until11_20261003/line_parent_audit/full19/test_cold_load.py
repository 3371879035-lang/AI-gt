import pathlib,sys,json,numpy as np
O=pathlib.Path(__file__).resolve().parent;sys.path.insert(0,str(O));from full19_decoder import Full19Model
p,fold,stage,out=sys.argv[1:];a=json.loads((O/f'data/warm_experts/{fold}/manifest.json').read_text())[stage]
with np.load(O/'data/dataset.npz') as z:x=z['X'][a['query_idx']]
m=Full19Model.load(p);np.save(out,m.predict(x),allow_pickle=False)
