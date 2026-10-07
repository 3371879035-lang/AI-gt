"""Restore the exact initial plan evidence without changing any running source."""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parent
current=(ROOT/'RESEARCH_PLAN.json').read_bytes()
initial=b''.join(line for line in current.splitlines(keepends=True) if b'"first_feedback_child"' not in line)
expected=json.loads((ROOT/'jobs/HIST_A0_AdditivePhysical_dev0.json').read_text('utf-8'))['feedback_sha256']
assert hashlib.sha256(initial).hexdigest()==expected,'Initial evidence must be byte-exact'
dst=ROOT/'feedback_snapshots'/(expected+'.json');dst.parent.mkdir(exist_ok=True)
if not dst.exists():dst.write_bytes(initial)
print('Archived exact initial feedback',expected)
