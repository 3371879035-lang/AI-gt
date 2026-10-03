"""90-minute or actual-result reflection triggers; invokes no paid/model APIs."""
import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
STATE=ROOT/'runtime/REFLECTION_CLOCK.json'
sys.dont_write_bytecode=True

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def now(): return datetime.now(timezone.utc)
def read(path): return json.loads(path.read_text(encoding='utf-8-sig'))
def write(value):
    STATE.parent.mkdir(parents=True,exist_ok=True)
    temp=STATE.with_suffix('.partial')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    temp.replace(STATE)
def owned(path):
    result=(ROOT/path).resolve()
    if not result.is_relative_to(ROOT): raise ValueError('Reflection evidence must be in steel3 root')
    return result
def state():
    return read(STATE) if STATE.exists() else {'last_complete_utc':None,'consumed_results':{},'active_reflection':None}
def result_files():
    patterns=('**/PAIR_REPORT.json','**/FIT_COMPLETE.json','**/PERSISTED.json','**/SCORER_REPORT.json',
              '**/RESULT_SIGNAL.json')
    found={}
    for pattern in patterns:
        for path in (ROOT/'model_dream').glob(pattern):
            if 'PROVENANCE' in path.parts: continue
            found[str(path.relative_to(ROOT))]=sha(path)
    return found
def due(current=None):
    s=state(); current=current or now(); results=result_files()
    new={p:h for p,h in results.items() if s['consumed_results'].get(p)!=h}
    last=datetime.fromisoformat(s['last_complete_utc']) if s['last_complete_utc'] else None
    elapsed=last is None or current-last>=timedelta(minutes=90)
    active=s.get('active_reflection')
    return {'status':'ALREADY_ACTIVE_DO_NOT_DUPLICATE' if active else ('REFLECTION_DUE' if elapsed or new else 'NOT_DUE'),
            'due':bool(not active and (elapsed or new)), 'new_results':new,'ninety_minutes_elapsed':elapsed,
            'last_complete_utc':s['last_complete_utc'],'active_reflection':active,
            'required_model':'gpt-6-astra','reasoning_effort':'ultra','is_new_training_gain':False}
def start(agent):
    s=state()
    if s.get('active_reflection'): raise ValueError('Reflection already assigned')
    s['active_reflection']={'agent':agent,'start_utc':now().isoformat(),'observed_results':result_files()}
    write(s);return s
def complete(report):
    s=state();p=owned(report)
    if not s.get('active_reflection') or not p.is_file(): raise ValueError('Actual assignment and report required')
    r=read(p)
    if r.get('model')!='gpt-6-astra' or r.get('reasoning_effort')!='ultra' or not r.get('reflection_complete'):
        raise ValueError('Completed Astra ultra reflection metadata required')
    s['consumed_results'].update(s['active_reflection']['observed_results'])
    s['last_complete_utc']=now().isoformat()
    s['last_report']={'path':str(p.relative_to(ROOT)),'sha256':sha(p),'agent':s['active_reflection']['agent']}
    s['active_reflection']=None;write(s);return s
def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['due','start','complete']);p.add_argument('argument',nargs='?');a=p.parse_args()
    if a.mode!='due' and not a.argument: p.error('Assignment/report argument required')
    result=due() if a.mode=='due' else start(a.argument) if a.mode=='start' else complete(a.argument)
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
