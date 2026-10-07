"""Final full-data refit boundary; never enabled for development evaluation."""
from pathlib import Path
import hashlib,json
import numpy as np

def validate_full_refit(config,entries,nfit,nquery):
    if config.get('deployment_only') is not True or nfit!=2754 or nquery!=1:
        raise ValueError('Only the canonical full-training refit and one in-sample inference probe are permitted')
    if config.get('fit_idx')!=list(range(2754)) or config.get('query_idx')!=[0]:
        raise ValueError('The probe must be the actual first training row, not fabricated validation IDs')
    if config.get('training_dataset_sha256')!=config.get('expected_training_dataset_sha256'):
        raise ValueError('Training dataset binding mismatch')
    if len(entries)!=13 or len({e['member_id'] for e in entries})!=13:
        raise ValueError('Expected the 13 canonical transferable W07 members')
    for e in entries:
        for kind in ('checkpoint','metadata','source'):
            if hashlib.sha256(Path(e[kind+'_path']).read_bytes()).hexdigest()!=e[kind+'_sha256']:
                raise ValueError('Full-refit artifact changed: '+kind)
        m=json.loads(Path(e['metadata_path']).read_text('utf-8'))
        if m['fit_idx']!=list(range(2754)) or m['fit_labels_only'] is not True or m['evaluation_labels_used'] is not False:
            raise ValueError('Wrong full-training provenance')
        if m['query_target_fields'] or not m['fitted_full_data_model_loaded']:
            raise ValueError('Require an honestly marked full-training checkpoint, without query targets')
        if m['source_sha256']!=e['source_sha256'] or m['weights_sha256']!=e['checkpoint_sha256']:
            raise ValueError('Source/weights metadata mismatch')
        if not np.isfinite(float(e['coefficient'])) or float(e['coefficient'])==0:
            raise ValueError('Invalid frozen lineage coefficient')
