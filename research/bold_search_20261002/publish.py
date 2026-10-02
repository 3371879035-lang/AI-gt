"""Publish task-owned source and aggregate evidence with an isolated Git index."""
from pathlib import Path
import os
import subprocess
import tempfile
from common import ROOT,read,write,sha
REPO=ROOT.parents[1]
BRANCH='codex/bold-search-20261002'
BASE='codex/aggressive-origin-20261002'
AGG={'GROUP_RISK_ORIGIN_PROPOSAL.json','FIT_SPOUT_RISK_DIAGNOSTIC.json','ACTUAL_FIT_GATE.json','ORDINARY_TRAJECTORY_GATE.json','AUDIT_EVIDENCE.json','WEIGHT_DISTRIBUTION_ORIGIN_PROPOSAL.json','ARITHMETIC_INTERACTION_ORIGIN_PROPOSAL.json','COLUMN_COMPRESSION_ORIGIN_PROPOSAL.json','ROOT_CURVE_INTERPRETATION.json','GRADIENT_HARD_TREE_ORIGIN_PROPOSAL.json','AXIAL_CONTEXT_ORIGIN_PROPOSAL.json','GITHUB_METHOD_SCOUT_20261002.json','RECOVERY_EVIDENCE.json','RECOVERY_COMPLETED.json','RETRIEVAL_PRE_FREEZE_PROTOCOL.json','LEARNED_SUPPORT_RETRIEVAL_ORIGIN_PROPOSAL.json','LEARNED_SUPPORT_RETRIEVAL_HOMOLOGY.json','NUMERICAL_EMBEDDING_ORIGIN_PROPOSAL.json','NUMERICAL_EMBEDDING_HOMOLOGY.json','GRAMMAR.json','SETTINGS.json','TESTS.json','SESSION.json','OUTER_FREEZE.json',
     'OUTER_REVIEW.json','REPORT.json','reviewed_jobs.json','FEEDBACK_REVIEW.json',
     'REPRESENTATIVE_CURVES_REVIEW.json','POLICY_REPLAY.json','T2_BASE_AUDIT.json','V4_PREPARE_SCHEMA_REPAIR.json',
     'V5_PREPARE_IMPORT_REPAIR.json','C063_CONTROL_AVAILABILITY.json',
     'C063_REMOTE_SOURCE_AUDIT.json','C063_ARCHIVE_LINK_AUDIT.json','CURRENT_PHASE.json',
     'SYMBOLIC_ORIGIN_PROPOSAL.json','PHASES_REVIEWED.json','OBLIQUE_ORIGIN_PROPOSAL.json',
     'LOCAL_LINEAR_ORIGIN_PROPOSAL.json','FUNCTION_PRESERVING_ORIGIN_PROPOSAL.json',
     'OBLIQUE_PRE_FREEZE_REPAIR.json','PRE_METRIC_GATE.json','CAPSULE_GATE.json',
     'FUNCTION_ORIGIN_PRE_FREEZE_REPAIR.json','FINITE_FIT_NEIGHBOR_DIAGNOSTIC.json',
     'NEIGHBORHOOD_RISK_PROPOSAL.json','PARAMETER_GEOMETRY_DIAGNOSTIC.json',
     'ADAPTIVE_GEOMETRY_PROPOSAL.json','ACTUAL_PRE_FREEZE_GATE.json',
     'OBLIVIOUS_ROUTING_ORIGIN_PROPOSAL.json','OBLIVIOUS_PRE_FREEZE_REPAIR.json',
     'CONDITIONAL_DISTRIBUTION_ORIGIN_PROPOSAL.json','DISTRIBUTION_ORIGIN_HOMOLOGY.json',
     'NATURAL_DISTRIBUTION_ORIGIN_PROPOSAL.json','RULE_ENSEMBLE_ORIGIN_PROPOSAL.json',
     'RULE_ENSEMBLE_HOMOLOGY.json','DISJOINT_RULE_ESTIMATION_PROPOSAL.json',
     'DISJOINT_RULE_HOMOLOGY.json','UTILITY_PROVENANCE.json','POSTERIOR_TREE_ORIGIN_PROPOSAL.json',
     'POSTERIOR_TREE_HOMOLOGY.json','SOFT_POSTERIOR_ORIGIN_PROPOSAL.json',
     'SOFT_POSTERIOR_HOMOLOGY.json','SOFT_POSTERIOR_PRE_FREEZE_PROTOCOL.json',
     'FIT_SPLIT_USAGE_DIAGNOSTIC.json','SHARED_SPLIT_ORIGIN_PROPOSAL.json',
     'SHARED_FIELD_PRE_FREEZE_PROTOCOL.json','FIT_SOFT_COORDINATE_DIAGNOSTIC.json',
     'RANK_GEOMETRY_ORIGIN_PROPOSAL.json','INNER_PROGRESS_READ.json','RANK_GEOMETRY_PRE_FREEZE_PROTOCOL.json','RANK_METADATA_REPAIR.json','LATENT_QUANTILE_ORIGIN_PROPOSAL.json','LATENT_QUANTILE_PRIMITIVE_GATE.json','LATENT_QUANTILE_PRE_FREEZE_PROTOCOL.json','AUDIT_COMPLETED.json','SEQUENTIAL_ATTENTION_ORIGIN_PROPOSAL.json','SEQUENTIAL_PRE_FREEZE_REPAIR.json','CHANNEL_NORMALIZATION_ORIGIN_PROPOSAL.json','PAIR_INTERPOLATION_ORIGIN_PROPOSAL.json','PAIR_INTERPOLATION_HOMOLOGY.json','PAIR_PRE_FREEZE_REPAIR.json'}


AGG.update({'AUDIT_LAUNCH.json','CORRECTION_JACOBIAN_RISK_PROPOSAL.json','CORRECTION_JACOBIAN_HOMOLOGY.json','CORRECTION_JACOBIAN_PRIMITIVE_GATE.json','HIDDEN_EDGE_FUNCTION_ORIGIN_PROPOSAL.json','HIDDEN_EDGE_HOMOLOGY.json','HIDDEN_EDGE_PRIMITIVE_GATE.json','KRONECKER_GRADIENT_ORIGIN_PROPOSAL.json','KRONECKER_GRADIENT_PRIMITIVE_GATE.json','KRONECKER_GRADIENT_HOMOLOGY.json','FACTOR_ADAPTATION_ORIGIN_PROPOSAL.json','FACTOR_ADAPTATION_PRIMITIVE_GATE.json','FIT_ADAPTATION_MATRIX_SCHEMA.json','ROBUST_CONDITIONAL_HEAD_PROPOSAL.json','ENCODER_META_ORIGIN_PROPOSAL.json','AUDIT_PLAN.json','AUDIT_LAUNCH_METADATA_REPAIR.json','PRE_FREEZE_REPAIR.json','ROLE_ADAPTATION_ORIGIN_PROPOSAL.json','INNER_PRELIMINARY_REVIEW.json','WHOLE_SUPPORT_ORIGIN_PROPOSAL.json','RELATION_GRAPH_ORIGIN_PROPOSAL.json','INNER_CHECKPOINT_REVIEW.json','GRAPH_AUDIT_INTERRUPTION_RECOVERY.json','PRELIMINARY_FEEDBACK_REVIEW.json'})


AGG.update({'CHECKPOINT_2100_V44_REVIEW.json',
            'TRAINING_BUDGET_DIAGNOSTIC_2100.json',
            'RSI_ORCHESTRATION_CORRECTION_PROPOSAL.json',
            'DELIVERY_2200_MANIFEST.json', 'DELIVERY_2200_FINAL.json',
            'AUTOMATION_CLOSEOUT.json'})


def git(*args,env=None,body=None):
    result=subprocess.run(['git',*args],cwd=REPO,env=env,input=body,
                           stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=90)
    if result.returncode:
        raise RuntimeError(result.stderr.decode('utf-8',errors='replace'))
    return result.stdout.decode('utf-8').strip()


def main():
    existing=git('ls-remote','--heads','origin','refs/heads/'+BRANCH)
    parent=existing.split()[0] if existing else git('ls-remote','--heads','origin','refs/heads/'+BASE).split()[0]
    git('cat-file','-e',parent+'^{commit}')
    paths=list(ROOT.glob('*.py'))+list(ROOT.glob('*.md'))+list((ROOT/'snapshot').glob('*.py'))
    paths += [ROOT/name for name in AGG if (ROOT/name).exists()]
    paths += [ROOT/'SUPERVISOR.txt']
    paths += list((ROOT/'policy').glob('*.json'))
    for directory in ('grownet_v2','crossfit_metric_v2','structured_fields_v3','anova_kernel_v3','tangent_function_v3','t2_residual_v4','honest_residual_v5','residual_loss_v5','score_partition_v6','functional_tensor_v7','adaptive_hinge_v8','orthogonal_tensor_v8','oblique_pursuit_v10','local_linear_forest_v11','function_preserving_v12','neighborhood_risk_v13','adaptive_geometry_v14','oblivious_tables_v15','conditional_density_v16','natural_distribution_v17','rule_ensemble_v18','disjoint_rules_v19','posterior_trees_v20','soft_posterior_v21','shared_split_v22','rank_geometry_v23','latent_quantile_primitives_v24','latent_quantile_v24','sequential_attention_v25','channel_normalization_v26','pair_interpolation_v27','numerical_embedding_v28','learned_retrieval_v29','axial_context_v30','grande_origin_v31_source','column_compression_v32','arithmetic_attention_v33','relation_graph_v34','whole_support_v35','role_adaptation_v36','encoder_meta_v37','robust_adaptation_v38','weight_distribution_v39','group_risk_v40','factor_adaptation_v41','kronecker_gradient_v42','hidden_edge_v43','correction_jacobian_v44'):
        folder=ROOT/directory
        if directory in ('orthogonal_tensor_v8','oblique_pursuit_v10','local_linear_forest_v11','function_preserving_v12','neighborhood_risk_v13','adaptive_geometry_v14','oblivious_tables_v15','conditional_density_v16','natural_distribution_v17','rule_ensemble_v18','disjoint_rules_v19','posterior_trees_v20','soft_posterior_v21','shared_split_v22','rank_geometry_v23','latent_quantile_v24','sequential_attention_v25','channel_normalization_v26','pair_interpolation_v27','numerical_embedding_v28','learned_retrieval_v29','axial_context_v30','grande_origin_v31_source','column_compression_v32','arithmetic_attention_v33','relation_graph_v34','whole_support_v35','role_adaptation_v36','encoder_meta_v37','robust_adaptation_v38','weight_distribution_v39','group_risk_v40','factor_adaptation_v41','kronecker_gradient_v42','hidden_edge_v43','correction_jacobian_v44') and not (folder/'READY.json').exists():continue
        paths += list(folder.glob('*.py'))+list(folder.glob('*.md'))
        if (folder/'READY.json').exists():paths.append(folder/'READY.json')
        if (folder/'UTILITY_PROVENANCE.json').exists():paths.append(folder/'UTILITY_PROVENANCE.json')
    # Include completed reviews and the current immutable phase without
    # publishing private job inputs, model artifacts or prediction arrays.
    for directory in ('next_mechanisms_v2','function_space_v3','t2_offset_v4','structured_residual_v5',
                      'score_supervision_v6','tensor_origin_v7','hinge_origin_v8','orthogonal_origin_v9','oblique_origin_v10','local_linear_origin_v11','function_origin_v12','neighborhood_origin_v13','adaptive_origin_v14','oblivious_origin_v15','distribution_origin_v16','natural_origin_v17','rule_origin_v18','disjoint_origin_v19','posterior_origin_v20','soft_origin_v21','shared_origin_v22','rank_origin_v23','quantile_origin_v24','sequential_origin_v25','channel_origin_v26','pair_origin_v27','embedding_origin_v28','retrieval_origin_v29','axial_origin_v30','grande_origin_v31','column_origin_v32','arithmetic_origin_v33','relation_origin_v34','whole_support_origin_v35','role_origin_v36','encoder_meta_origin_v37','robust_origin_v38','weight_distribution_origin_v39','group_risk_origin_v40','factor_origin_v41','kronecker_origin_v42','hidden_edge_origin_v43','correction_risk_origin_v44'):
        folder=ROOT/directory
        if not folder.exists():continue
        if directory in ('function_origin_v12','neighborhood_origin_v13','adaptive_origin_v14') and not (folder/'CAPSULE_GATE.json').exists():continue
        paths += list(folder.glob('*.py'))+list(folder.glob('*.md'))
        paths += list((folder/'snapshot').glob('*.py'))+list((folder/'policy').glob('*.json'))
        for name in AGG|{'DATA_MANIFEST.json','HISTORICAL_CONTROL_REVIEW.json'}:
            if (folder/name).exists():paths.append(folder/name)
    # A source-preparation agent may be writing the export pipeline. Publish
    # only after it has a real gate; production artifacts remain private.
    export_source=ROOT/'full_export_v7'
    if (export_source/'READY.json').exists():
        paths += list(export_source.glob('*.py'))+list(export_source.glob('*.md'))
        for name in ('READY.json','FULL_EXPORT_ENGINEERING_REVIEW.json','PARENT_RUNTIME_CHECK.json'):
            if (export_source/name).exists():paths.append(export_source/name)
    names=sorted({path.relative_to(REPO).as_posix() for path in paths})
    if any('/data/' in name or '/results/' in name or name.endswith(('.pkl','.npz','.csv','.zip','.pt')) for name in names):
        raise ValueError('Private training/model artifacts in publication scope')
    head=git('rev-parse','HEAD');dirty=git('status','--porcelain','-uno')
    index=Path(git('rev-parse','--git-path','index'))
    if not index.is_absolute():index=REPO/index
    original_hash=sha(index)
    fd,temp=tempfile.mkstemp(prefix='bold-source-index-',dir=ROOT);os.close(fd);Path(temp).unlink()
    spec=Path(temp+'.paths');env=dict(os.environ,GIT_INDEX_FILE=temp,GIT_LITERAL_PATHSPECS='1')
    try:
        git('read-tree',parent,env=env)
        spec.write_bytes(b'\0'.join(name.encode('utf-8') for name in names)+b'\0')
        git('add','--pathspec-from-file='+str(spec),'--pathspec-file-nul',env=env)
        tree=git('write-tree',env=env)
        changes=set(git('diff-tree','--no-commit-id','--name-only','-r',parent,tree).splitlines())
        if not changes:
            print('No new scoped source/aggregate changes');return
        if not changes<=set(names):raise ValueError('Unexpected commit changes')
        active=read(ROOT/'CURRENT_PHASE.json') if (ROOT/'CURRENT_PHASE.json').exists() else {}
        active_phase=active.get('phase')
        finished=(ROOT/active_phase/'REPORT.json').exists() if active_phase else (ROOT/'REPORT.json').exists()
        message=('Record feedback-driven structural research and exact T2 provenance\n\n'
                 'Add lawful T2 residual functions, honest conditional distributions and original-unit loss mechanisms. '
                 'Document matched local controls, protected unseen branches and source-bound engineering checks. '
                 'Scope: task-owned code and aggregate evidence only; no row-level data, labels or model weights. '
                 'Local diagnostics do not establish an official score or a full submission candidate.\n')
        commit=git('commit-tree',tree,'-p',parent,body=message.encode('utf-8'))
        git('push','origin',commit+':refs/heads/'+BRANCH)
        if git('ls-remote','--heads','origin','refs/heads/'+BRANCH).split()[0]!=commit:
            raise RuntimeError('Remote verification failed')
        ref='refs/heads/'+BRANCH
        old=git('rev-parse',ref) if existing else '0'*40
        git('update-ref',ref,commit,old)
        if git('rev-parse','HEAD')!=head or sha(index)!=original_hash or git('status','--porcelain','-uno')!=dirty:
            raise RuntimeError('Main checkout changed; inspect without restoring')
        record=dict(branch=BRANCH,parent=parent,commit=commit,remote_verified=True,
                    main_HEAD_index_tracked_dirt_preserved=True,published_files=names,
                    phase_completed=finished,current_phase=active_phase,source_and_aggregate_only=True)
        write(ROOT/'GITHUB_RECORD.json',record)
        print(commit)
    finally:
        Path(temp).unlink(missing_ok=True);spec.unlink(missing_ok=True)


if __name__=='__main__':main()
