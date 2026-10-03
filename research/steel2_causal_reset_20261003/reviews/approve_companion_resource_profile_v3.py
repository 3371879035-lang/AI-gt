"""Correct finite dev1 count with bound metadata; no labels/models/fits."""
from pathlib import Path
import json,hashlib,datetime
R=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
old=R/'reviews/PHYSICAL_COMPANION_MEASURED_RESOURCE_PROFILE_V2.json'
assert sha(old)=='f89a9b84d4f91430f6f257ed4c872bc12b28db8374dfb787f09aaca82463a917'
v=json.loads(old.read_text('utf-8'));m=R/'data/parents_w07/dev1/metadata.json';meta=json.loads(m.read_text('utf-8-sig'))
rows={t['stage']:(len(t['fit_idx']),len(t['eval_idx'])) for t in meta['fit_trace']}
assert rows['selection_valid']==(1101,276) and rows['outer_valid']==(1377,688)
for rel,h in v['evidence_sha256'].items():assert sha(R/rel)==h
v.update(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),previous_profile_sha256=sha(old),max_fit_rows=1377,canonical_dev1_stage_rows={'selection_fit':1101,'inner':276,'refit':1377,'outer_X':688},canonical_dev1_metadata_sha256=sha(m),revision_reason='Actual dev1 retained metadata has1101/276 and1377/688, one more fitrow than dev0 measured1376. Fixed32neighbors/48width/batch128 unchanged; batch ceiling still9/11. .7GiB retains >30percent measured peakmargin for .073percent maxfitrow difference. Full nestedboundary4680 separately required.')
v['scope']='Unchanged companion graph/backend, canonical dev1 maximum1377fit rows, batch128, native1, fixed26 ownfit stages; no other graph and no simultaneouscold'
p=R/'reviews/PHYSICAL_COMPANION_MEASURED_RESOURCE_PROFILE_V3.json';p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n','utf-8');print(json.dumps(dict(path=str(p),sha256=sha(p),rows=rows['outer_valid'])))
