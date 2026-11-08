"""Compare surviving R16 objects and archive identities without changing originals."""
import runtime
from runtime import X,XT,load_base
from pathlib import Path
from zipfile import ZipFile
import numpy as np,json,joblib,sys,types

if __name__=='__main__':
    out=Path('D:/AI钢铁/C17_rebuild/identified_seed170104_20261102/base_variant_check');out.mkdir()
    archive_rows=[]
    for path in Path('D:/AI钢铁资料').rglob('*.zip'):
        with ZipFile(path) as z:
            for v in z.infolist():
                if v.filename.endswith('/model16.joblib'):
                    archive_rows.append(dict(archive=str(path),member=v.filename,bytes=v.file_size,crc=v.CRC))
    groups={}
    for row in archive_rows:groups.setdefault((row['bytes'],row['crc']),[]).append(row)
    (out/'archive_model16_variants.json').write_text(json.dumps(list(groups.values()),indent=2),'utf-8')

    # Only the base is inspected. Avoid importing the alternate branch's runner.
    stub=types.ModuleType('model17');stub.Round17Regressor=type('Round17Regressor',(),{})
    sys.modules['model17']=stub
    sys.path.insert(0,'C:/Users/huani/Desktop/round17_research_checkpoint')
    other=joblib.load('C:/Users/huani/Desktop/round17_research_checkpoint/outputs/model17.joblib').base
    saved=load_base();rows={}
    for label,x in [('training',X),('prediction',XT)]:
        d=other.predict(x)-saved.predict(x)
        rows[label]=dict(mean_absolute=np.abs(d).mean(0).tolist(),maximum_absolute=np.abs(d).max(0).tolist())
    for key in ['time','iron']:
        a=getattr(saved.base,key);b=getattr(other.base,key)
        rows[key+'_parameters']={v:float(np.max(np.abs(np.asarray(getattr(a,v))-np.asarray(getattr(b,v))))) for v in ['p','c','mean','std']}
    joblib.dump(other,out/'alternate_embedded_model16.joblib',compress=3)
    report=dict(archive_entries=len(archive_rows),unique_archive_model16_variants=len(groups),embedded_R16_comparison=rows)
    (out/'comparison.json').write_text(json.dumps(report,indent=2),'utf-8');print(json.dumps(report,indent=2),flush=True)
