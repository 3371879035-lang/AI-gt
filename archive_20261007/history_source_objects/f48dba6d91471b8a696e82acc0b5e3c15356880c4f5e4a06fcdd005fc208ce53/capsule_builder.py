"""Pure stage capsule assembler. No Torch/data load/process/GPU/launch.

SSL files physically exclude FIT labels and query features. This assembler does
not freeze or admit research, and never changes a previously created capsule.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse
import hashlib
import json
import shutil
from packet_contract import require,sha,write_new

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
CODE_FILES=('feature_model.py','stage_engine.py','packet_contract.py','research_worker.py','saved_audit.py','control_schema.py')

def canonical_digest(value):return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def build(out):
    out=Path(out).resolve();require(out.is_relative_to(HERE) and not out.exists(),'New capsule target must stay in owned production directory')
    schema=BASE/'controller_v1/control_schema.py'
    require(schema.is_file() and not schema.is_symlink(),'Actual controllerowner schema required')
    sources={n:(schema if n=='control_schema.py' else HERE/n) for n in CODE_FILES}
    require(all(p.is_file() and not p.is_symlink() for p in sources.values()),'All actual reviewed worker code must exist')
    source_hashes={n:sha(p) for n,p in sources.items()};source_bundle=canonical_digest(source_hashes)
    for name in ('feature_model.py','stage_engine.py'):
        require(sha(BASE/name)==source_hashes[name],'Production copy must preserve audited mathematical source')
    proposal=BASE/'MODEL_SELECTED_NEXT_MECHANISM_PROPOSAL.json';amend=HERE/'RAW_COORDINATE_AMENDMENT.json'
    require(sha(proposal)=='ab1460c34c4e95fe2abd38810d233e93a2eea9f679fbc52e8e8c3bf35f205026','Original completed proposal binding')
    amendment=read(amend);scope_refs=amendment['separated_packets']
    out.mkdir();stage_refs={}
    for scope in ('repeat_f0_inner','repeat_f1_inner','repeat_f2_inner'):
        origin_ref=scope_refs[scope];require(sha(origin_ref['path'])==origin_ref['sha256'],'Actual immutable raw packet assembly receipt')
        raw=read(origin_ref['path']);refs=raw['files']
        require(raw['query_truth_physically_absent'] and raw['targets_physically_absent_from_SSL_features'],'Raw source isolation')
        for stage in ('ssl','head'):
            root=out/scope/stage;root.mkdir(parents=True)
            files={}
            for name,source in sources.items():
                shutil.copyfile(source,root/name);require(sha(root/name)==source_hashes[name],'Exact copied code')
                files[name]=source_hashes[name]
            names={'features':'features.pt'} if stage=='ssl' else {'features':'features.pt','targets':'targets.pt','query':'query.pt'}
            packets={}
            for kind,name in names.items():
                ref=refs[kind];require(sha(ref['path'])==ref['sha256'],'Actual scoped separated packet')
                shutil.copyfile(ref['path'],root/name);require(sha(root/name)==ref['sha256'],'Copied packet bytes')
                files[name]=ref['sha256'];packets[kind]=dict(file=name,sha256=ref['sha256'],ordered_ids_sha256=ref['ordered_ids_sha256'])
            scope_binding={'FIT_features_sha256':refs['features']['sha256'],'ordered_FIT_ids_sha256':refs['features']['ordered_ids_sha256']}
            if stage=='head':scope_binding.update(FIT_targets_sha256=refs['targets']['sha256'],query_features_sha256=refs['query']['sha256'],ordered_query_ids_sha256=refs['query']['ordered_ids_sha256'])
            manifest=dict(schema='feature_stage_capsule_v1',scope=scope,stage=stage,simulation_only=False,
                source_hashes=source_hashes,packets=packets)
            write_new(root/'CAPSULE.json',manifest)
            actual={str(p.relative_to(root)).replace('\\','/') for p in root.rglob('*') if p.is_file()}
            require(actual==set(files)|{'CAPSULE.json'} and not any(p.is_symlink() for p in root.rglob('*')),'Strict actual stage file inventory')
            stage_refs[scope+'__'+stage]=dict(path=str(root),manifest_sha256=sha(root/'CAPSULE.json'),source_bundle_sha256=source_bundle,scope_binding=scope_binding)
    receipt=dict(schema='feature_source_only_stage_capsule_assembly_v1',at_utc=datetime.now(timezone.utc).isoformat(),
        source_hashes=source_hashes,source_bundle_sha256=source_bundle,proposal_sha256=sha(proposal),raw_coordinate_amendment_sha256=sha(amend),
        stages=stage_refs,scientific_updates=0,engineering_updates=0,freeze_created=False,live_launch=False,
        SSL_labels_and_query_features_physically_absent=True,all_capsules_actual_file_whitelist_checked=True,
        builder_source_sha256=sha(__file__))
    write_new(out/'CAPSULE_ASSEMBLY.json',receipt)
    return dict(path=str(out/'CAPSULE_ASSEMBLY.json'),sha256=sha(out/'CAPSULE_ASSEMBLY.json'),source_bundle_sha256=source_bundle)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',required=True);args=parser.parse_args()
    print(json.dumps(build(args.out),ensure_ascii=False))
