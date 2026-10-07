"""DEFERRED generated-only tensor check: explicit root synthetic gate required.
No officialdata/weights imports. Four tiny ownrefit2 calls =8updates16VJPs.
"""
import pathlib,json,os
P=pathlib.Path(__file__).resolve().parent
if not (P/'ROOT_SYNTHETIC_GATE.json').exists():raise RuntimeError('Synthetic resource gate absent; no tensor import')
g=json.loads((P/'ROOT_SYNTHETIC_GATE.json').read_text())
import hashlib
if g.get('status')!='ROOT_APPROVED_ONE_GENERATED_TENSOR_CONTRACT' or g.get('main_sha256')!=hashlib.sha256((P/'main.py').read_bytes()).hexdigest():raise ValueError('Synthetic source gate')
import main as m
np=m.np;torch=m.torch
names=['spout_no']+['generated_field_'+str(i) for i in range(21)]
x=np.zeros((32,22));x[:16,0]=1;x[16:,0]=2;x[:,1]=np.linspace(-1,1,32)
y=np.column_stack((np.full(32,500.),140.+x[:,1]));parent=np.column_stack((np.full(32,501.),np.full(32,140.)))
results={}
for arm in ('unadapted','adapted'):
 c={**m.FIXED,'arm':arm};settings={**c,'epochs':2}
 result=m.fit_predict({'arm':arm},x,y,parent,x[::-1].copy(),parent[::-1].copy(),names,m.SEED,selected_settings=settings)
 assert result['diagnostics']['training_VJP_calls']==4 and result['diagnostics']['optimizer_updates']==2
 assert np.array_equal(result['prediction'][:,0],parent[::-1,0])
 # Persistence of generated ownstate only, no official model.
 path=P/('GENERATED_'+arm+'.pt');result['model'].save(path);loaded=m.Model.load(path)
 assert np.array_equal(loaded.predict(x[::-1].copy(),parent[::-1].copy()),result['prediction'])
 again=m.fit_predict({'arm':arm},x,y,parent,x[::-1].copy(),parent[::-1].copy(),names,m.SEED,selected_settings=settings)
 assert np.array_equal(again['prediction'],result['prediction'])
 results[arm]=result['curves']
assert not np.array_equal(result['prediction'],parent[::-1])
(P/'TENSOR_REPORT.json').write_text(json.dumps({'status':'GENERATED_TENSOR_PASS','curves':results,'generated_fitcalls':4,'generated_updates':8,'training_VJPs':16,'officialfits':0,'freshchildcold':'DEFERRED','selectionpath':'DEFERRED'},indent=2),'utf-8')
