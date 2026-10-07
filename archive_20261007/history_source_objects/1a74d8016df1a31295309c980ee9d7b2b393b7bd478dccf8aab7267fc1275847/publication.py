"""Reuse the audited Git-data transport; whitelist only this new task's files."""
from pathlib import Path
import importlib.util,json,hashlib,argparse
ROOT=Path(__file__).resolve().parent
source=ROOT/'git_transport_source.py'
if not source.exists():source=ROOT.parent/'20261002_structural_reset'/'publish_reset.py'
spec=importlib.util.spec_from_file_location('isolated_git_transport',source)
transport=importlib.util.module_from_spec(spec);spec.loader.exec_module(transport)
transport.ROOT=ROOT;transport.BRANCH='codex/steel2-until22-20261002';transport.PREFIX='research/steel2_until22_20261002/'
original_api=transport.api
def api(endpoint,*args,**kwargs):
    if endpoint=='git/ref/heads/codex/steel2-20261001':endpoint='git/ref/heads/codex/structural-reset-20261002'
    return original_api(endpoint,*args,**kwargs)
transport.api=api
def collect():
    paths=list(ROOT.glob('*.py'))+list((ROOT/'snapshots').rglob('*.py'))
    if (ROOT/'data/warm_experts/source/distribution.py').is_file():
        paths.append(ROOT/'data/warm_experts/source/distribution.py')
    # Include transport source so publication code has no missing local import
    # in the repository; it is source only and contains no credential values.
    transport_copy=ROOT/'git_transport_source.py'
    if not transport_copy.exists():transport_copy.write_bytes(source.read_bytes())
    paths.append(transport_copy)
    paths.extend(ROOT.glob("CONTROLLER_RECOVERY_*.json"))
    for name in ('RESEARCH_PLAN.md','NEXT_PROPOSAL.md','SUPERVISOR.txt','SETTINGS.json','HISTORY_REVIEW.json','REVIEW_01.json','REVIEW_02.json','REVIEW_03.json','REVIEW_04.json','REVIEW_05.json','REVIEW_06.json','REVIEW_07.json','REVIEW_08.json','REVIEW_09.json','REVIEW_09_CLARIFICATION.json','REVIEW_10.json','REVIEW_11.json','REVIEW_12.json','REVIEW_13A.json','REVIEW_13B.json','REVIEW_14A.json','REVIEW_14B.json',
                 'REVIEW_14C.json','REVIEW_15A.json','REVIEW_15B.json','REVIEW_15C.json','REVIEW_15D.json','REVIEW_15E.json','REVIEW_16A.json','REVIEW_16B.json','REVIEW_16C.json','REVIEW_16D.json','EXPERT_KERNEL_RESOURCE_SMOKE.json','EXPERT_ADMISSION_UPDATE.json','JOINT_GP_RESOURCE_SMOKE.json','LOCAL_RESULTS_SUMMARY.json','BATCH_01_PROPOSAL.json','BATCH_02_PROPOSAL.json','BATCH_03_PROPOSAL.json',
                 'BATCH_04_PROPOSAL.json','BATCH_05_PROPOSAL.json','BATCH_06_PROPOSAL.json','BATCH_07_PROPOSAL.json','BATCH_08_PROPOSAL.json','BATCH_09_PROPOSAL.json','BATCH_10_PROPOSAL.json','BATCH_11_PROPOSAL.json','BATCH_12_PROPOSAL.json','BATCH_13_PROPOSAL.json','BATCH_14_PROPOSAL.json','BATCH_15_PROPOSAL.json','BATCH_16_PROPOSAL.json','BATCH_17_PROPOSAL.json','ENCODER_FREEZE_CLARIFICATION.json','POLICY_STATE.json','CURRENT_STATE.md','TEST_REPORT.json','INPUT_AUDIT.json'):
        if (ROOT/name).is_file():paths.append(ROOT/name)
    for name in ('REVIEW_16E.json','REVIEW_17.json','REVIEW_18.json','REVIEW_19.json','REVIEW_20.json',
                 'BATCH_18_PROPOSAL.json','BATCH_19_PROPOSAL.json','BATCH_20_PROPOSAL.json','BATCH_20_DISPATCH.json',
                 'BATCH_21_PROPOSAL.json','BATCH_21_DISPATCH.json','REVIEW_21.json',
                 'BATCH_22_PROPOSAL.json','BATCH_22_DISPATCH.json','REVIEW_22.json',
                 'BATCH_23_PROPOSAL.json','BATCH_23_DISPATCH.json','REVIEW_23.json',
                 'BATCH_24_PROPOSAL.json','BATCH_24_DISPATCH.json','REVIEW_24.json',
                 'BATCH_25_PROPOSAL.json','BATCH_25_DISPATCH.json','REVIEW_25.json',
                 'BATCH_26_PROPOSAL.json','BATCH_26_DISPATCH.json','REVIEW_26.json','AGOP_RESOURCE_SMOKE.json',
                 'BATCH_27_PROPOSAL.json','BATCH_27_DISPATCH.json','RANKED_SOURCE_DERIVATION.json','GITHUB_METHOD_REVIEW.md',
                 'REVIEW_27.json','BATCH_28_PROPOSAL.json','BATCH_28_DISPATCH.json',
                 'REVIEW_28_PUBLIC.json','BATCH_29_PROPOSAL.json','BATCH_29_DISPATCH.json',
                 'REVIEW_29.json','BATCH_30_PROPOSAL.json','BATCH_30_DISPATCH.json',
                 'REVIEW_30.json','BATCH_31_PROPOSAL.json','BATCH_31_DISPATCH.json',
                 'REVIEW_31A.json','REVIEW_31B.json','REVIEW_31B_CORRECTION.json','REVIEW_31_SOLVER_FAILURES.json','REVIEW_32A.json','REVIEW_32B.json','BATCH_32_PROPOSAL.json','BATCH_32_DISPATCH.json','BATCH_33_PROPOSAL.json','BATCH_33_DISPATCH.json','REVIEW_33.json','BATCH_34_PROPOSAL.json','BATCH_34_DISPATCH.json','REVIEW_34.json','BATCH_35_PROPOSAL.json','BATCH_35_DISPATCH.json','REVIEW_35.json','BATCH_36_PROPOSAL.json','BATCH_36_DISPATCH.json','REVIEW_36.json','BATCH_37_PROPOSAL.json','BATCH_37_DISPATCH.json','REVIEW_37.json','BATCH_38_PROPOSAL.json','BATCH_38_DISPATCH.json','STRATEGY_CORRECTION_20261002.json'):
        if (ROOT/name).is_file():paths.append(ROOT/name)
    for name in ('REVIEW_38A.json','REVIEW_38B.json','BATCH_38_PUBLISH_RECEIPT.json',
                 'BATCH_39_PROPOSAL.json','BATCH_39_DISPATCH.json','BATCH_39_PUBLISH_RECEIPT.json','REVIEW_39A.json',
                 'REVIEW_39B.json','BATCH_40_PROPOSAL.json','BATCH_40_DISPATCH.json','BATCH_40_PUBLISH_RECEIPT.json','ENSEMBLE_RESOURCE_SMOKE.json',
                 'REVIEW_40.json','REVIEW_41A.json','REVIEW_41B.json','BATCH_41_PROPOSAL.json','BATCH_41_DISPATCH.json','BATCH_41_PUBLISH_RECEIPT.json','HARD_TREE_RESOURCE_SMOKE.json',
                 'BATCH_42_PROPOSAL.json','BATCH_42_DISPATCH.json','BATCH_42_PUBLISH_RECEIPT.json','SEQUENTIAL_ATTENTION_RESOURCE_SMOKE.json'):
        if (ROOT/name).is_file():paths.append(ROOT/name)
    for name in ('REVIEW_42.json','REVIEW_43A.json','BATCH_42_BN_DEFECT.json','EVIDENCE_EXCLUSIONS.json',
                 'SEQUENTIAL_BN_REPAIR_DERIVATION.json','SEQUENTIAL_BN_REPAIR_RESOURCE_SMOKE.json',
                 'BATCH_43_PROPOSAL.json','BATCH_43_DISPATCH.json','BATCH_43_PUBLISH_RECEIPT.json'):
        if (ROOT/name).is_file():paths.append(ROOT/name)
    for name in ('REVIEW_43B.json','REVIEW_43B_NUMERIC_ERRATA.json','BATCH_44_PROPOSAL.json','BATCH_44_DISPATCH.json','BATCH_44_PUBLISH_RECEIPT.json','CROSSFIT_ROUTING_RESOURCE_SMOKE.json','RESOURCE_ADMISSION_44.json','RESEARCH_CONTROLLER_AUDIT.json','REVIEW_44.json'):
        if (ROOT/name).is_file():paths.append(ROOT/name)
    entries=[]
    for name in ('FINAL_REPORT.md','FINAL_SUMMARY.json','PUBLIC_RESEARCH_LEDGER.jsonl','CLOSEOUT_CORRECTIONS.json','SESSION_CLOSED.json','ARCHIVE_INDEX.json','DELIVERY_INDEX.json','AUTOMATION_CLOSEOUT.json'):
        if (ROOT/name).is_file():paths.append(ROOT/name)
    for name in ('BATCH_45_PROPOSAL.json','BATCH_45_DISPATCH.json','BATCH_45_PUBLISH_RECEIPT.json','BATCH_45_START_VERIFICATION.json','DISCOVERY_NODE_45.json','ALIGNED_COMMITTEE_RESOURCE_SMOKE.json','REVIEW_45.json'):
        if (ROOT/name).is_file():paths.append(ROOT/name)
    for path in sorted(set(paths)):
        raw=path.read_bytes()
        if len(raw)>2_000_000:raise ValueError('Unexpectedly large publication source')
        entries.append(dict(path=transport.PREFIX+path.relative_to(ROOT).as_posix(),mode='100644',type='blob',content=raw.decode('utf-8-sig')))
    (ROOT/'PUBLISH_MANIFEST.json').write_text(json.dumps(dict(raw_rows_models_predictions_published=False,files=[dict(path=e['path'],sha256=hashlib.sha256(e['content'].encode()).hexdigest()) for e in entries]),indent=2)+'\n','utf-8')
    return entries
transport.collect=collect
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--dry-run',action='store_true');print(json.dumps(transport.publish(parser.parse_args().dry_run),ensure_ascii=False))
