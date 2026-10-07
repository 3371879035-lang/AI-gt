import pathlib,json,sys,numpy as np
O=pathlib.Path(__file__).resolve().parent;sys.path.insert(0,str(O));from world_decoder import World
model,fold,out=sys.argv[1:]
with np.load(O/'data/dataset.npz') as z:X=z['X']
a=json.loads((O/f'data/warm_experts/{fold}/manifest.json').read_text())['refit'];m=World.load(model);np.save(out,m.predict(X[a['query_idx']]),allow_pickle=False)
