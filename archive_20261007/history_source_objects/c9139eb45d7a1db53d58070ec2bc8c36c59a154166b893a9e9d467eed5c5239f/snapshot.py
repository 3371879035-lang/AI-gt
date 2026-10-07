import ctypes,json,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
class MEM(ctypes.Structure):
    _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ['totalphys','availphys','totalpage','availpage','totalvirtual','availvirtual','extended']]
m=MEM();m.length=ctypes.sizeof(MEM);ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
d={'time':time.time(),'expert_arrays':len(list((ROOT/'full_work'/'experts').glob('*.npy'))),
   'free_ram_gib':m.availphys/2**30,'memory_load_percent':m.load}
status=ROOT/'evidence'/'runtime_status.json'
if status.exists():
    d['runs']=[{'mode':r['mode'],'pid':r.get('pid'),'returncode':r['returncode']} for r in json.loads(status.read_text('utf-8'))['runs']]
with (ROOT/'evidence'/'resource_observations.jsonl').open('a',encoding='utf-8') as f:
    f.write(json.dumps(d)+'\n')
print(json.dumps(d))
