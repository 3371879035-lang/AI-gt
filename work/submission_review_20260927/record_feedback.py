"""Record the user's evaluator receipt; preserve all prediction/champion bytes."""
from pathlib import Path
import csv
import hashlib
import io
import json
from datetime import datetime,timezone
from zipfile import ZipFile

HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
SUB=REPO/'work/structural_dream_20260927_r04_submission'
RAW='split=synthetic_round2_v2, samples=322, wmape_iron=0.035057, wmape_time=0.034940, answer_sha256=ef2a5fa946f504b39e952c0d27875e0fd563e0800fdeaa6b85ea1dc82bcc03d7总得分96.5002'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text('utf8'))
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf8',newline='\n')

def main():
    bestpath=REPO/'CURRENT_BEST.json';before=sha(bestpath);best=read(bestpath)['current_best']
    assert best['version']=='ProductAugmented_322' and best['score']==96.5067
    zipfile=SUB/'submission/求放过_AugmentedSparseJoint_322_submission.zip';csvfile=SUB/'submission/result.csv'
    assert sha(zipfile)=='f67cc35e95f2aabe3849ab828d592b7bccd6ffac67b91ee63c5f7ccb9e4b4805'
    assert sha(csvfile)=='df0ead5755f8c9ed2d1c4bff12a1a38f604731ac68e78335d6de7a2e42d94e2e'
    assert sha(Path.home()/'Downloads'/zipfile.name)==sha(zipfile)
    with ZipFile(zipfile) as z:
        assert z.namelist()==['result.csv'] and z.testzip() is None
        assert z.read('result.csv')==csvfile.read_bytes()
    directory=SUB/'official_feedback';directory.mkdir(exist_ok=True)
    receiptpath=directory/'OFFICIAL_SCORE.json'
    if receiptpath.exists():raise FileExistsError('Preserve original receipt')
    receipt=dict(recorded_at=datetime.now(timezone.utc).isoformat(),version='AugmentedSparseJoint_322',
        split='synthetic_round2_v2',samples=322,score=96.5002,wmape_iron=.035057,wmape_time=.034940,
        answer_sha256='ef2a5fa946f504b39e952c0d27875e0fd563e0800fdeaa6b85ea1dc82bcc03d7',
        submission_zip_sha256=sha(zipfile),result_csv_sha256=sha(csvfile),raw_feedback=RAW,
        score_source='user_reported_official_evaluator_feedback; account not independently queried',
        submission_identity='Associated with the immediately preceding recommendation; delivered bytes verified locally. Evaluator answer hash is not an uploaded-file hash.',
        status='official_scored_not_promoted',official_best=best['score'],official_delta_vs_best=-.0065,
        iron_wmape_delta_vs_best=0.,time_wmape_delta_vs_best=.000130,
        rounding_note='User total preserved exactly; component WMAPEs are rounded.',
        current_best_file_sha256_unchanged=before,
        submission=str(zipfile.relative_to(REPO).as_posix()),prediction=str(csvfile.relative_to(REPO).as_posix()))
    write(receiptpath,receipt)
    ledgerpath=REPO/'SUBMISSION_LEDGER.csv'
    with ledgerpath.open(encoding='utf8',newline='') as f:r=csv.DictReader(f);fields=r.fieldnames;rows=list(r)
    matches=[r for r in rows if r['version']==receipt['version']];assert len(matches)==1
    entry=matches[0];assert entry['status']=='unscored_candidate'
    entry.update(status='official_scored_not_promoted',score='96.5002',wmape_iron='0.035057',wmape_time='0.034940')
    with ledgerpath.open('w',encoding='utf8',newline='') as f:w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(rows)
    assert sha(bestpath)==before
    write(HERE/'RECEIPT_INTEGRITY.json',dict(current_best_unchanged=True,current_best_sha256=before,
        recommendation_zip_unchanged=True,zip_sha256=sha(zipfile),csv_sha256=sha(csvfile),
        receipt_sha256=sha(receiptpath),ledger_row_status=entry['status'],no_training=True,no_automatic_upload=True))
    print(json.dumps(dict(score=receipt['score'],official_delta=-.0065,current_best_unchanged=True),ensure_ascii=False))

if __name__=='__main__':main()
