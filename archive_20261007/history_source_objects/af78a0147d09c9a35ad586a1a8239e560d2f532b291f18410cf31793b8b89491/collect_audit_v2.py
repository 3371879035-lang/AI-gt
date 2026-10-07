"""Read only this task's replacement audit identity and completion receipts."""
import json
import psutil
from driver import ROOT,RROOT,remote,write
def main():
    data=remote(f'''import json,pathlib
p=pathlib.Path({RROOT!r})/'audit_v2'
print(json.dumps({{n:json.loads((p/n).read_text()) for n in ['AUDIT_DRIVER.json','AUDIT_COMPLETED.json','AUDIT_FAILED.json','PROGRESS.json'] if (p/n).exists()}}))
''')
    for name,v in data.items():write(ROOT/('V2_'+name),v)
    print(dict(completed='AUDIT_COMPLETED.json' in data,failed='AUDIT_FAILED.json' in data,
        progress=data.get('PROGRESS.json'),driver=data.get('AUDIT_DRIVER.json'),
        audited_states=len(data.get('AUDIT_COMPLETED.json',{}).get('rows',[]))))
if __name__=='__main__':main()
