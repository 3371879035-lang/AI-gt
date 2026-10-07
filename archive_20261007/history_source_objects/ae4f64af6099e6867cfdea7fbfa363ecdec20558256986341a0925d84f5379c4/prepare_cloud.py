"""Create portable FIT-only GPU packets from the user-authorized cloud archive.

Query labels are retained exclusively in local metric_only files. Existing cloud
sources/checkpoints are never edited or rerun. A6000 is selected using recorded
own-inner depth diagnostics, not test/outer scores. This is an existing-architecture
risk intervention, not a new foundation model or a hyperparameter sweep.
"""
import ast
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
CLOUD = Path(r'C:\Users\huani\Desktop\AI+钢铁云\02_研究工程')
SOURCE = CLOUD / 'cloud_steel_high_upside_20261001/table_episode_learner_20261002'

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def write(p, value):
    Path(p).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')

def arrsha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def main():
    out = ROOT / 'input_packets'
    if (out/'PACKETS.json').exists():
        raise RuntimeError('Completed preparation exists; do not repeat')
    out.mkdir(exist_ok=True)
    (ROOT/'metric_only').mkdir(exist_ok=True)
    (ROOT/'source').mkdir(exist_ok=True)
    source_path = SOURCE/'model.py'
    text = source_path.read_text(encoding='utf-8-sig')
    parsed = ast.parse(text)
    wanted = {'Attention','Block','EpisodeTransformer','lr_at'}
    parts = [ast.get_source_segment(text, node) for node in parsed.body
             if isinstance(node, (ast.ClassDef,ast.FunctionDef)) and node.name in wanted]
    assert len(parts) == 4
    header = '"""Exact neural class bodies from cloud table_episode_learner; runtime-only GPU fork."""\nimport math\nimport torch\nfrom torch import nn\n'
    (ROOT/'source/episode_net.py').write_text(header+'\n\n'.join(parts)+'\n', encoding='utf-8')
    # All nn.Module class bodies are verbatim; unsupported CPU affinity/import
    # side effects are not carried into the immutable GPU source.
    scopes = json.loads((SOURCE/'reports/PREFIT_FREEZE.json').read_text(encoding='utf-8-sig'))['scopes']
    fpath = CLOUD/'cloud_steel_research/data/train_features.csv'
    tpath = CLOUD/'cloud_steel_research/data/train_samples.csv'
    features = pd.read_csv(fpath).set_index('sample_id')
    assert len(features)==2754 and features.index.is_unique
    records = {}
    with tpath.open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            records[row['sample_id']] = row
    assert len(records)==2754
    entries=[]
    for fold in range(3):
        scope_name=f'repeat_f{fold}_inner'
        scope=next(x for x in scopes if x['name']==scope_name)
        checkpoint=SOURCE/'continuation_6000_20261002/artifacts'/scope_name/'multi_column/step06000.pt'
        report_path=checkpoint.parent/'REPORT.json'
        report=json.loads(report_path.read_text(encoding='utf-8-sig'))
        report_string=json.dumps(report)
        # Source report must independently bind the exact checkpoint bytes.
        assert sha(checkpoint) in report_string, 'Checkpoint hash absent from its source report'
        pkt=torch.load(checkpoint,map_location='cpu',weights_only=False)
        print(scope_name,'checkpoint keys',list(pkt))
        assert pkt['step']==6000
        meta=pkt['meta']
        ids=list(meta['fit_ids']);qids=list(scope['query_ids'])
        assert set(ids)==set(scope['fit_ids']) and not set(ids)&set(qids)
        x=features.loc[ids].to_numpy(float)
        mean=np.array(meta['feature_mean']);std=np.array(meta['feature_std'])
        z=np.clip((x-mean)/std,-8,8);z[:,meta['skipped_auxiliary_nearconstant_indices']]=0
        cat=np.array([int(records[x]['spout_no'])-1 for x in ids],dtype=np.int64)
        y=np.array([[float(records[x]['tap_iron']),float(records[x]['tap_time_len'])] for x in ids])
        tm=np.array(meta['log_target_mean']);ts=np.array(meta['log_target_std'])
        tasks=np.column_stack([z,(np.log(y)-tm)/ts]).astype('float32')
        z=z.astype('float32')
        assert arrsha(z)==meta['input_feature_array_sha256']
        assert arrsha(tasks)==meta['FIT_supervision_array_sha256']
        qraw=features.loc[qids].to_numpy(float)
        qz=np.clip((qraw-mean)/std,-8,8);qz[:,meta['skipped_auxiliary_nearconstant_indices']]=0
        qcat=np.array([int(records[x]['spout_no'])-1 for x in qids],dtype=np.int64)
        qy=np.array([[float(records[x]['tap_iron']),float(records[x]['tap_time_len'])] for x in qids])
        # Plain structured state; no historical Python model class/pickle paths.
        packet=dict(schema='cloud_episode_GPU_risk_v1',scope=scope_name,
            model_state=pkt['model_state'],optimizer_state=pkt['optimizer_state'],
            config=pkt['config'],source_step=6000,source_checkpoint_sha256=sha(checkpoint),
            sampler_rows_rng=pkt['sampler_rows_rng'],sampler_features_rng=pkt['sampler_features_rng'],
            sampler_targets_rng=pkt['sampler_targets_rng'],torch_rng=pkt['torch_rng'],
            x=torch.from_numpy(z),cat=torch.from_numpy(cat),tasks=torch.from_numpy(tasks),
            physical_y=torch.from_numpy(y),fit_mean_y=torch.from_numpy(y.mean(0)),
            target_mean=torch.from_numpy(tm),target_std=torch.from_numpy(ts),
            query_x=torch.from_numpy(qz.astype('float32')),query_cat=torch.from_numpy(qcat),
            fit_ids=ids,query_ids=qids,banks=meta['support_bank_permutations'],
            meta=meta,query_truth_physically_absent=True)
        target=out/f'{scope_name}.pt';torch.save(packet,target)
        np.savez_compressed(ROOT/'metric_only'/f'{scope_name}.npz',query_ids=np.array(qids),query_y=qy)
        entries.append(dict(scope=scope_name,file=target.name,sha256=sha(target),fit_rows=len(ids),query_rows=len(qids),
            source_checkpoint=str(checkpoint),source_sha256=sha(checkpoint),source_report_sha256=sha(report_path),
            actual_FIT_features_and_targets_exact=True,source_step=6000,
            GPU_packet_contains_query_truth=False))
    write(out/'PACKETS.json',dict(entries=entries,source_model_sha256=sha(source_path),
        portable_class_sha256=sha(ROOT/'source/episode_net.py'),official_features_sha256=sha(fpath),
        official_train_samples_sha256=sha(tpath),archive_modified=False,outer_and_test_files_opened=False,
        existing_inner_rows_reused=True,selection_basis='6000 completed state before documented own-inner decline at8000'))
    write(ROOT/'CLOUD_ARCHIVE_REVIEW.json',dict(
        directory=str(CLOUD),primary_baseline='C063 source present; historical official96.5134 separate',
        reviewed=['00_说明与校验/README_云端钢铁研究保存说明.txt','CYCLE1_SUMMARY.json',
            'table_episode_learner_20261002/model.py','table_episode_learner_20261002/data.py',
            'table_episode_learner_20261002/RESULTS_THROUGH_6000.md',
            'table_episode_learner_20261002/sealed_readout_8000_20261002/RESULT_BRIEF.md',
            'support_context_full_20261002/REPORT.md','realmlp_optimized_20261002/REPORT.md'],
        conclusions=['MSE8000 recipe and ALL-FIT inference contrast are already negative; not restarted',
            'Matched original-unit risk intervention starts at lawful own-FIT6000 state with complete AdamW and RNG',
            'Neural architecture is already historical, not new or full pretrained TabPFN',
            'No source/archive mutation; no other AI directories accessed']))

if __name__=='__main__': main()
