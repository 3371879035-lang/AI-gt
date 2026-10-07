"""Single immutable STATE read, explicit artifact list, no waiting or truth."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text('utf-8'))
def save_new(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():raise ValueError('Never overwrite an earlier independent cut')
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def capture(run_dir,out,fresh_forward='none'):
    root=Path(run_dir).resolve();out=Path(out);raw=(root/'STATE.json').read_bytes();state=json.loads(raw.decode('utf-8'));session=read(root/'SESSION.json');points=[];dispatches=[]
    for ix,e in enumerate(state['events']):
        if e['event']=='actual_geometry_rung_started':
            job=root/'jobs'/(e['segment']+'.json');dispatches.append(dict(event_index=ix,family=e['job'],segment=e['segment'],job_path=str(job),job_sha256=sha(job)))
        if e['event']!='actual_checkpoint_feedback':continue
        outdir=root/'results'/e['segment'];job=root/'jobs'/(e['segment']+'.json');r=read(outdir/'RESULT.json');m=read(outdir/'INNER_METRIC.json')
        if sha(outdir/'RESULT.json')!=e['current_RESULT_sha256'] or sha(outdir/'INNER_METRIC.json')!=e['current_INNER_METRIC_sha256']:raise ValueError('Recorded completed feedback artifacts changed')
        points.append(dict(event_index=ix,family=e['job'],segment=e['segment'],job_path=str(job),job_sha256=sha(job),RESULT_path=str(outdir/'RESULT.json'),RESULT_sha256=sha(outdir/'RESULT.json'),INNER_METRIC_path=str(outdir/'INNER_METRIC.json'),INNER_METRIC_sha256=sha(outdir/'INNER_METRIC.json'),checkpoint_path=r['checkpoint_path'],checkpoint_sha256=r['checkpoint_sha256'],model_path=str(outdir/'model.pkl'),model_sha256=r['model_sha256'],prediction_path=str(outdir/'prediction.npz'),prediction_sha256=r['prediction_sha256'],curve_path=str(outdir/'CURVES.json'),curve_sha256=r['curves_sha256'],events_path=str(outdir/'STAGES.json'),events_sha256=r['stage_events_sha256'],loss_path=m['loss_path'],loss_sha256=m['loss_sha256'],per_encoder_steps=r['per_encoder_steps'],total_encoder_optimizer_updates=r['total_encoder_optimizer_updates']))
    if len(points)!=state['completed_segments']:raise ValueError('One-cut completed feedback count mismatch')
    selected=[p['segment'] for p in points] if fresh_forward=='all' else []
    cut=out.with_name(out.stem+'_STATE.json');cut.parent.mkdir(parents=True,exist_ok=True)
    if cut.exists():raise ValueError('Never overwrite an earlier STATE cut')
    cut.write_bytes(raw);marker=root/'COMPLETED.json';completed=read(marker) if marker.exists() else None
    terminal=completed is not None and completed['completed_segments']==len(points) and all(r['status']=='stop' for r in state['jobs'].values())
    value=dict(schema='crossfit_role_fixed_readonly_cut_v1',captured_at_utc=datetime.now(timezone.utc).isoformat(),run_dir=str(root),SESSION_path=str(root/'SESSION.json'),SESSION_sha256=sha(root/'SESSION.json'),STATE_cut_path=str(cut),STATE_cut_sha256=hashlib.sha256(raw).hexdigest(),event_count=len(state['events']),completed_points=len(points),points=points,dispatches=dispatches,sources=session['sources'],fresh_forward_points=selected,fresh_forward_requested_at_capture=fresh_forward,forward_scope='Each explicitly selected completed model once, same heldout batch, both fixed branches, no FIT optimization',driver=dict(path=str(root/'DRIVER.json'),sha256=sha(root/'DRIVER.json')) if(root/'DRIVER.json').exists() else None,completion_marker=dict(path=str(marker),sha256=sha(marker)) if completed else None,terminal_matching_cut=terminal,query_truth_loaded=False,optimizer_updates=0,no_live_followup_or_wait=True)
    save_new(out,value);return value
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--run-dir',required=True);a.add_argument('--out',required=True);a.add_argument('--fresh-forward',choices=('none','all'),default='none');v=a.parse_args();d=capture(v.run_dir,v.out,v.fresh_forward);print(json.dumps(dict(points=d['completed_points'],forward_points=len(d['fresh_forward_points']),terminal=d['terminal_matching_cut'])))
