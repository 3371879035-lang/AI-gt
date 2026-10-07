import argparse,csv,hashlib,io,json,math,zipfile
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args()
m=json.loads((HERE/'RECIPE.json').read_text(encoding='utf-8'))
for x in m['inputs']:
    assert sha(HERE/x['file'])==x['sha256']
with zipfile.ZipFile(HERE/'inputs/E235.zip') as z:
    assert z.namelist()==['result.csv'];rows=list(csv.reader(io.StringIO(z.read('result.csv').decode('utf-8-sig'))))
with (HERE/'inputs/test_samples.csv').open(encoding='utf-8-sig',newline='') as f:meta=list(csv.DictReader(f))
assert len(rows)==323 and [r[0] for r in rows[1:]]==[r['sample_id'] for r in meta]
vectors=[]
for item in m['members']:
    path=HERE/item['file'];assert sha(path)==item['sha256']
    with np.load(path,allow_pickle=False) as z:
        pred=np.asarray(z['pred'],dtype=np.float64)
        assert pred.shape==(322,2) and np.isfinite(pred).all()
        vectors.append(pred[:,1].copy())
assert len(vectors)==141
pooled=np.mean(np.stack(vectors),axis=0)
out=Path(a.output);out.mkdir(exist_ok=False)
lines=[','.join(rows[0])+'\n']
changed=0
for r,meta_row,new in zip(rows[1:],meta,pooled):
    if meta_row['spout_no']=='1':
        assert math.isfinite(float(new)) and float(new)>0
        value='%.10f'%new;changed+=1
    else:
        assert meta_row['spout_no']=='2';value=r[2]
    lines.append(','.join([r[0],r[1],value])+'\n')
assert changed==164
blob=''.join(lines).encode('utf-8');(out/'result.csv').write_bytes(blob)
info=zipfile.ZipInfo('result.csv',date_time=(2026,10,3,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=0o600<<16
name='求放过_SP1_POOL141_bf_tap_predict_round2.zip'
with zipfile.ZipFile(out/name,'w') as z:z.writestr(info,blob,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
print(json.dumps({'csv_sha256':hashlib.sha256(blob).hexdigest(),'zip_sha256':sha(out/name),'path':str(out/name),'spout1_rows':164,'spout2_rows':158,'training_updates':0,'saved_model_inference_calls':0,'cached_function_decodes':1},ensure_ascii=False))
