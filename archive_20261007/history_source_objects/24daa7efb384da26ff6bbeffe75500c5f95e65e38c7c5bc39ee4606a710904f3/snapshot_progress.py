from pathlib import Path
import json,ctypes,time,datetime
ROOT=Path(__file__).resolve().parent
M=type('MemoryStatus',(ctypes.Structure,),{'_fields_':[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ['total','available','page_total','page_available','virtual_total','virtual_available','extended']]})
m=M();m.length=ctypes.sizeof(m);ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
record={'time':time.time(),'iso':datetime.datetime.now().astimezone().isoformat(),
 'expert_arrays':len(list((ROOT/'full_work'/'experts').glob('*.npy'))),'available_ram_gib':m.available/2**30,'memory_load_percent':m.load}
with (ROOT/'evidence'/'runtime_observations.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n')
print(json.dumps(record,ensure_ascii=False))
