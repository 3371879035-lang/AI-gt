import csv, hashlib, json, os, shutil, subprocess, time
from pathlib import Path
import numpy as np
ROOT = Path(Path('D:/钢铁归档_20261007/CURRENT_SUBMISSION_AUDIT.txt').read_text(encoding='utf-8'))
TEAM = 'AIC-2026-53177580-求放过-复赛-张一涵'
package = ROOT/'unpacked_parameters'/TEAM
data = ROOT/'probe_data'
assert not data.exists()
shutil.copytree(ROOT/'test_only_data', data)
f = data/'test_features.csv'
with f.open(encoding='utf-8-sig', newline='') as handle:
    rows = list(csv.DictReader(handle)); fields = list(rows[0])
old = float(rows[-1]['coal_rate']); rows[-1]['coal_rate'] = str(old*1.01)
with f.open('w', encoding='utf-8', newline='') as handle:
    writer = csv.DictWriter(handle, fields); writer.writeheader(); writer.writerows(rows)
env = os.environ.copy()
env.update(COLD_AUDIT_ROOT=str(ROOT),AUDIT_VENV='D:/python',AUDIT_PHASE='weights',PYTHONPATH=str(ROOT/'guard'),PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
out = ROOT/'probe_output'
assert not out.exists()
cmd = ['D:/python/python.exe','-u','-X','utf8','-B',str(package/'AIC-2026-53177580-算法代码/reproduce_end_to_end.py'),'--data-dir',str(data),'--mode','weights','--work',str(out)]
start = time.perf_counter()
with (ROOT/'evidence/probe_stdout.log').open('w',encoding='utf-8') as stdout, (ROOT/'evidence/probe_stderr.log').open('w',encoding='utf-8') as stderr:
    r = subprocess.run(cmd, cwd=package, env=env, stdout=stdout, stderr=stderr)
def read(path):
    with path.open(encoding='utf-8-sig') as h:
        records = list(csv.DictReader(h))
    return [x['sample_id'] for x in records], np.array([[float(x['pred_tap_iron']),float(x['pred_tap_time_len'])] for x in records])
ids, base = read(ROOT/'weights_output/result.csv')
new_ids, new = read(out/'result.csv')
assert ids == new_ids
_, eb = read(ROOT/'weights_output/e235/result.csv')
_, en = read(out/'e235/result.csv')
delta = new-base
proof = {'purpose':'controlled cross-sample dependence diagnostic; not a candidate', 'changed_row_id':rows[-1]['sample_id'], 'changed_feature':'coal_rate', 'old_value':old, 'new_value':old*1.01, 'changed_input_rows':1, 'unchanged_input_rows':321, 'timestamp_columns_available':False, 'chronological_order_not_inferred_from_row_order':True, 'seconds':time.perf_counter()-start, 'returncode':r.returncode, 'nonzero_exit_expected_due_to_intentionally_changed_input_sha':True, 'unmodified_rows_changed_final_time':int(np.count_nonzero(delta[:-1,1])), 'unmodified_rows_max_abs_final_time_delta':float(np.abs(delta[:-1,1]).max()), 'unmodified_rows_max_abs_iron_delta':float(np.abs(delta[:-1,0]).max()), 'unmodified_rows_max_abs_e235_raw_time_delta':float(np.abs(en[:-1,1]-eb[:-1,1]).max()), 'changed_row_time_delta':float(delta[-1,1]), 'first_row_time_delta':float(delta[0,1]), 'source_files_modified':False, 'original_data_modified':False, 'classification_zips_used':False, 'interpretation':'Batch mean centering creates cross-sample dependence. Available four-table data has no reference_time; this probe does not establish which sample is temporally future. Strict online no-future-information compliance cannot be concluded from successful reproduction.'}
(ROOT/'evidence/BATCH_DEPENDENCE_PROBE.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(proof,ensure_ascii=False,indent=2))
assert r.returncode in (0,1)
