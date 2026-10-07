"""Single atomic STATE cut to an explicit immutable audit list; never wait."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text('utf-8'))
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():raise ValueError('Never overwrite a prior audit cut')
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def capture(run_dir,out):
    root=Path(run_dir).resolve();out=Path(out);raw=(root/'STATE.json').read_bytes();state=json.loads(raw.decode('utf-8'));session=read(root/'SESSION.json')
    rows=[]
    for ix,event in enumerate(state['events']):
        if event['event']!='actual_checkpoint_feedback':continue
        segment=event['segment'];artifact=root/'results'/segment;job=root/'jobs'/(segment+'.json');r=read(artifact/'RESULT.json');m=read(artifact/'INNER_METRIC.json')
        if sha(artifact/'RESULT.json')!=event['current_RESULT_sha256'] or sha(artifact/'INNER_METRIC.json')!=event['current_INNER_METRIC_sha256']:raise ValueError('Actual feedback artifact changed')
        rows.append(dict(event_index=ix,family=event['job'],segment=segment,job_path=str(job),job_sha256=sha(job),RESULT_path=str(artifact/'RESULT.json'),RESULT_sha256=sha(artifact/'RESULT.json'),INNER_METRIC_path=str(artifact/'INNER_METRIC.json'),INNER_METRIC_sha256=sha(artifact/'INNER_METRIC.json'),checkpoint_path=r['checkpoint_path'],checkpoint_sha256=r['checkpoint_sha256'],model_path=str(artifact/'model.pkl'),model_sha256=r['model_sha256'],prediction_path=str(artifact/'prediction.npz'),prediction_sha256=r['prediction_sha256'],curve_path=str(artifact/'CURVES.json'),curve_sha256=r['curves_sha256'],events_path=str(artifact/'STAGES.json'),events_sha256=r['stage_events_sha256'],loss_path=m['loss_path'],loss_sha256=m['loss_sha256'],base_RNC_step=r['base_RNC_step'],additional_MAE_steps=r['additional_MAE_steps']))
    cut=out.with_name(out.stem+'_STATE.json');cut.parent.mkdir(parents=True,exist_ok=True)
    if cut.exists():raise ValueError('Never overwrite a prior STATE cut')
    cut.write_bytes(raw)
    doc=dict(schema='warm_readonly_explicit_audit_cut_v1',captured_at_utc=datetime.now(timezone.utc).isoformat(),run_dir=str(root),SESSION_path=str(root/'SESSION.json'),SESSION_sha256=sha(root/'SESSION.json'),STATE_cut_path=str(cut),STATE_cut_sha256=hashlib.sha256(raw).hexdigest(),event_count=len(state['events']),completed_points=len(rows),STATE_completed_segments=state['completed_segments'],points=rows,sources=session['sources'],driver=dict(path=str(root/'DRIVER.json'),sha256=sha(root/'DRIVER.json')) if(root/'DRIVER.json').exists() else None,fresh_forward_points=[],fresh_forward_not_implicitly_authorized=True,no_live_followup_or_wait=True,query_truth_loaded=False,optimization_updates=0)
    if len(rows)!=state['completed_segments']:raise ValueError('Captured feedback count differs from actual completed segments')
    save(out,doc);return doc
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--run-dir',required=True);a.add_argument('--out',required=True);v=a.parse_args();d=capture(v.run_dir,v.out);print(json.dumps(dict(captured_points=d['completed_points'],source_cut=d['STATE_cut_sha256'])))
