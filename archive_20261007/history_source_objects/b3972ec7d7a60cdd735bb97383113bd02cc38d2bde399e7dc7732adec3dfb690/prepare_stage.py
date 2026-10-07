"""Explicit pre-freeze preparation; no candidate training or metric readout."""
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'source'))
from engine import prepare_packet_from_legacy, sha, write

def main():
    verified=ROOT.parent/'OFFICIAL_ZIP_PROVENANCE_REVIEW.json'
    official=json.loads(verified.read_text())
    entries=json.loads((ROOT.parent/'input_packets/PACKETS.json').read_text())['entries']
    prepared=[]
    for entry in entries:
        source=ROOT.parent/'input_packets'/entry['file']
        assert sha(source)==entry['sha256']
        prepared.append(prepare_packet_from_legacy(source,ROOT/'input_packets'/entry['file'],
            official_provenance_sha256=sha(verified)))
    write(ROOT/'PACKETS.json',dict(entries=prepared,truth_stays_local=True,
        latest_official_train_verified=True,source_audit_sha256=sha(verified),
        no_legacy_models_optimizers_banks=True))
    print(json.dumps(dict(prepared=prepared,candidate_training_started=False)))

if __name__=='__main__':main()
