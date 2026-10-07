"""Audit actual same-fold V32 320-step prefix before independent freeze."""
import time
from pathlib import Path
import numpy as np
from common import read,write,sha
from deep_model import Model

ROOT=Path(__file__).resolve().parent
OLD=Path('D:/AI+钢铁/research/bold_search_20261002/column_origin_v32')

def main():
    plan=read(OLD/'SESSION.json')['plans']['dev0'];data=Path(plan['inner'])
    if sha(data)!=plan['inner_sha256']:raise ValueError('Actual data source')
    d=dict(np.load(data,allow_pickle=False));records=[]
    # Two cold representation controls and PC Time: enough to verify all shared paths.
    for name in ('C_direct_row_only','C_direct_induced_column','C_time_query_scaling_pc'):
        olddir=OLD/'results'/('inner_'+name+'_dev0');old=read(olddir/'RESULT.json')
        c=dict(old['config']);c.update(max_steps=32768,checkpoints=[0,80,160,320])
        m=Model(c);m.bind_ids(d['fit_ids'],d['query_ids']);start=time.monotonic()
        h=m.advance(d['fit_x'],d['fit_y'],320,selection=(d['query_x'],d['selection_y']),seed=20261002)
        if h['curves']!=read(olddir/'CURVES.json') or h['stage_events']!=read(olddir/'STAGES.json'):raise ValueError('Actual prefix trajectory mismatch '+name)
        p=m.select_for_inference().predict(d['query_x'])
        with np.load(olddir/'prediction.npz',allow_pickle=False) as expected:
            if not np.array_equal(p,expected['prediction']) or not np.array_equal(d['query_ids'],expected['query_ids']):raise ValueError('Actual prefix prediction/ID mismatch '+name)
        records.append(dict(config=name,fold='dev0',steps=320,curves_events_prediction_ID_exact=True,
            seconds=time.monotonic()-start,data_sha256=sha(data),old_source_job=old['id'],old_model_sha256=old['model_sha256']))
        write(ROOT/'ACTUAL_PREFIX_PROGRESS.json',dict(records=records,completed=len(records)));print(name+' exact',flush=True)
    write(ROOT/'ACTUAL_PREFIX_GATE.json',dict(passed=True,records=records,official_or_outer_labels_used=False))

if __name__=='__main__':main()
