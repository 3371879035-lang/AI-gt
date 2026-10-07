"""Compact aggregate evidence for Codex review; no publication of prediction rows."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parent
def slim(row):
    if not isinstance(row,dict):return row
    return {k:v for k,v in row.items() if ('loss' in k or 'wmape' in k or 'risk' in k or 'epoch' in k or k in ('selected','phase','score')) and isinstance(v,(float,int,bool,list))}
def main():
    rows=[]
    for p in sorted((ROOT/'results').glob('*.json')):
        r=json.loads(p.read_text('utf-8'));curves=json.loads(Path(r['curves_path']).read_text('utf-8'))
        curve_rows={}
        for stage in ('selection','refit'):
            data=curves.get(stage,[])
            if isinstance(data,dict):data=data.get('epochs',data.get('history',[]))
            if isinstance(data,list):curve_rows[stage]=[slim(x) for x in data[:2]+data[-2:]]
        rows.append(dict(job=r['job_id'],score_delta=r['score_delta_vs_same_local_parent'],
            target_wmape=r['metrics'],train=r['train_metrics'],inner=r['selection_metrics'],
            epochs=r['selected_settings'].get('epochs'),seconds=r['seconds'],curves=curve_rows))
    print(json.dumps(rows,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
