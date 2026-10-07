"""Archive all executed outcomes and deferred identities; verify source bytes."""
from pathlib import Path
import json,hashlib,shutil
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def copy(p,d):d.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,d)
def main():
    import cycle
    cycle.validate(HERE)
    counts={};deferred={}
    for name,stage in [('r23','structural_dream_20260927_r23_relations'),('r24','structural_dream_20260927_r24_relation_control')]:
        group=HERE/'runs'/name;ex=read(group/'EXECUTION.json')
        if ex['status']!='completed':raise ValueError('Unfinished group')
        for path,digest in ex['input_sha256'].items():
            if sha(REPO/path)!=digest:raise ValueError('Changed source/input: '+path)
        expected={j['scheduler_job_id'] for p in ex['plans'] for j in p['job_provenance']}
        actual={x['id'] for x in ex['execution']['results'] if x['status']=='completed'}
        if expected!=actual:raise ValueError('Execution differs')
        counts[name]=len(actual)
        for fold in ('dev0','dev1'):
            run=HERE.parent/stage/'runs'/fold;b=read(run/'BATCH.json');sel=read(run/'SELECTED_JOBS.json')
            deferred[name+'/'+fold]=[j['id'] for j in b['jobs'] if j['id'] not in sel['job_ids']]
            for job in b['jobs']:
                src=run/'jobs'/job['id']
                if job['id'] not in sel['job_ids']:
                    if src.exists():raise ValueError('Deferred result unexpectedly exists')
                    continue
                z=read(src/'result.json')
                if z['status']!='completed' or z['proposal']!=job or sha(src/'prediction.npz')!=z['prediction_sha256']:raise ValueError('Result mismatch')
                for k,digest in job['source_hashes'].items():
                    if sha(REPO/k)!=digest:raise ValueError('Frozen source changed')
                for f in ('result.json','prediction.npz'):copy(src/f,HERE/'evidence'/name/fold/'jobs'/job['id']/f)
            for f in ('PROTOCOL.json','BATCH.json','SELECTED_JOBS.json','FEEDBACK.json'):
                copy(run/f,HERE/'evidence'/name/fold/f)
        for f in ('EXECUTION.json','PLAN.json','V7_BINDING.json'):copy(group/f,HERE/'evidence'/name/f)
        for f in ('STATE.json','EVENTS.json'):copy(group/'scheduler'/f,HERE/'evidence'/name/f)
    files={p.relative_to(HERE).as_posix():sha(p) for p in (HERE/'evidence').rglob('*') if p.is_file()}
    result=dict(status='verified',jobs=counts,deferred=deferred,files=files,official_pointer_sha256=sha(REPO/'CURRENT_BEST.json'),
        note='All selected outputs and controls; unexecuted alternatives remain unknown. Raw source snapshots/logs retained locally.')
    (HERE/'EVIDENCE_MANIFEST.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print({'jobs':counts,'archived_files':len(files),'deferred':deferred})
if __name__=='__main__':main()
