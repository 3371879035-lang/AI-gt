"""Windows preparation-only private manifest checks; no fit or model inference."""
from pathlib import Path
from types import SimpleNamespace
import json
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import windows_t2_runner as runner


def main():
    capsule = HERE / 'cold_source_capsule'
    contract = runner.read(HERE / 'WINDOWS_T2_CONTRACT.json')
    probe = HERE / 'WINDOWS_PRIVATE_SCOPE_CHECK'
    probe.mkdir(exist_ok=False)
    entry = runner.imported_entry()
    records = []
    for fold in range(3):
        private = runner.clone_sealed_inputs(capsule, probe / f'fold{fold}', contract, str(fold))
        root, manifest = entry.checked_capsule(SimpleNamespace(capsule=str(private)))
        if root != private or manifest['records'] != [contract['exact_roles'][fold]]:
            raise ValueError('Original entry rejected the private Windows role')
        fit_files = sorted(path.relative_to(private).as_posix() for path in private.rglob('FIT.npz'))
        if fit_files != [f'fold{fold}/FIT.npz']:
            raise ValueError('Other-fold label packet entered the private capsule')
        scope = runner.check_packets(private, contract, [fold])[0]
        records.append(dict(fold=fold, accepted_by_original_checked_capsule=True,
             source_bytes_and_selected_packets_match_master=True,
             private_manifest_sha256=runner.sha(private/'MANIFEST.json'),
             current_FIT_label_packet_count=1, other_fold_FIT_label_packets_absent=True,
             selected_query_target_fields_absent=True, scope=scope))
    runner.write(HERE/'WINDOWS_PRIVATE_SCOPE_CHECK.json',dict(status='pass_private_manifest_and_packet_isolation_only',
         folds=records, frozen_master_manifest_sha256=runner.sha(capsule/'MANIFEST.json'),
         training_started=False, model_inference_started=False, GPU_used=False,
         no_archived_weights_loaded=True, actual_Windows_training_tested=False))
    print(json.dumps(dict(status='pass_private_manifest_and_packet_isolation_only', training_started=False)))


if __name__ == '__main__':
    main()
