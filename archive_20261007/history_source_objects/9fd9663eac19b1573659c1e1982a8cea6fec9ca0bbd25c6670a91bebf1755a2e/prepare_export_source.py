"""Generate an isolated export source derivative; does not prepare a candidate.

The original exporter is not edited. Source changes are confined to actual
external selection provenance and the recovery model entry. Full FIT, parent
replay and two-fresh-process verification stay in the reviewed old exporter.
"""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'deep_transformer/full_export.py'
DEST=Path(__file__).parent/'full_export_recovery.py'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
source=BASE.read_text(encoding='utf-8')
old=source
source=source.replace('Private complete CPU export for an actual completed own-inner deep recipe.',
    'Private complete CPU export for an externally selected recovery recipe.')
source=source.replace("ORIGINAL_ROOT=Path('D:/AI+钢铁/research/overnight_breakthrough_20261003/deep_transformer')",
    "ORIGINAL_ROOT=Path('D:/AI+钢铁/research/overnight_breakthrough_20261003/representation_recovery_v1')\nBRIDGE_ROOT=Path('D:/AI+钢铁/research/overnight_breakthrough_20261003/representation_bridge_v1')")
source=source.replace("BUILD_ROOT=ORIGINAL_ROOT/'full_builds'","BUILD_ROOT=BRIDGE_ROOT/'full_builds'")
start=source.index('def recipe_from_actual(result_path):');end=source.index('def direct_inputs(helper):')
source=source[:start]+'''def recipe_from_actual(result_path):
    # A later checkpoint's selected_state is not the externally chosen model.
    verifier=module(BRIDGE_ROOT/'provenance.py','recovery_selected_source_provenance')
    return verifier.recipe_from_selected_result(result_path)
'''+source[end:]
start=source.index('def head_module(b):');end=source.index('def head_x(raw,origin,parent=None):')
source=source[:start]+'''def head_module(b):
    sys.path.insert(0,str(b/'head_source'))
    for name in ('recovery_model','deep_model','column_runtime','common'):
        if name in sys.modules:
            require(Path(sys.modules[name].__file__).resolve().is_relative_to((b/'head_source').resolve()),'Model module came from another runtime')
    import recovery_model
    return recovery_model
'''+source[end:]
assert source!=old
compile(source,str(DEST),'exec')
DEST.write_text(source,encoding='utf-8')
record=dict(status='DERIVATIVE_SOURCE_PREPARED_NOT_EXECUTED',original_exporter=str(BASE),original_exporter_sha256=sha(BASE),
    derivative_exporter=str(DEST),derivative_exporter_sha256=sha(DEST),changes=[
    'Actual external best_source RESULT+metric receipt+job binding replaces internal selection curve expectation',
    'Model entry recovery_model.py replaces deep_model.py; all preserved base source hashes still required',
    'Private build destination in independent bridge subtree'],
    unchanged=['Official2754 full FIT and322 unlabelled test schema','Time lawful historical FIT OOF and full query parent helper','Frozen budget with selection=None','Cold initialization for new full FIT','Old Iron preservation','Fresh frozen parent replay','Two independent process CSV/ZIP exact checks'],
    optimizer_updates=0,candidate_build_prepared=False,full_FIT_performed=False,export_or_submission_ready=False,
    caveat='Source preparation and compile only; actual candidate preparation/full FIT/inference/verification remain future root-authorized work.')
(DEST.parent/'EXPORT_SOURCE_DERIVATION.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print({k:record[k] for k in ('status','optimizer_updates','candidate_build_prepared','export_or_submission_ready')})
