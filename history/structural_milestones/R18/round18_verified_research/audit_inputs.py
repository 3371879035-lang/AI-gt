"""Verify retained branch evidence; optionally verify the original archive bytes."""
from pathlib import Path
import json,hashlib,argparse,zipfile
root=Path(__file__).resolve().parent
h=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
a=argparse.ArgumentParser();a.add_argument('--archive',type=Path);a=a.parse_args()
prior=json.loads((root/'evidence/input_identity_audit.json').read_text())
expected=h(root/'evidence/round17_research_predictions.csv')
alt=root/'evidence/alternate17';actual=h(alt/'result.csv');config=json.loads((alt/'frozen17.json').read_text())
rec=dict(incumbent_csv_sha256=expected,retained_alternate_csv_sha256=actual,retained_alternate_config=config['version'],same_csv=expected==actual,retained_evidence_matches_original_audit=expected==prior['round17_submitted_csv_sha256'] and actual==prior['mounted_checkpoint_csv_sha256'],original_archive_rechecked=False)
if a.archive:
 with zipfile.ZipFile(a.archive) as z:
  csv=z.read('round17_research_checkpoint/outputs/result.csv')
 rec.update(original_archive_rechecked=True,archive_sha256=h(a.archive),archive_matches_recorded=h(a.archive)==prior['mounted_checkpoint_sha256'],archive_csv_matches_retained=hashlib.sha256(csv).hexdigest()==actual)
print(json.dumps(rec,indent=2))
