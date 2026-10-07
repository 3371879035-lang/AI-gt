"""Rebuild reported submission history and measure prediction disagreement.

Read-only inputs. No hidden labels, score fitting, new prediction rows, or models.
All writes stay inside this new isolated history directory.
"""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import base64
import csv
import hashlib
import io
import json
import zipfile
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent / '20261003_root_cause'
HEADERS = ['sample_id', 'pred_tap_iron', 'pred_tap_time_len']

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def read_artifact(path):
    path = Path(path)
    raw = path.read_bytes()
    zip_sha = None
    if path.name.endswith('.b64'):
        raw = base64.b64decode(raw)
    if path.name.endswith('.zip') or path.name.endswith('.zip.b64'):
        zip_sha = sha(raw)
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            assert z.namelist() == ['result.csv'], (str(path), z.namelist())
            assert z.testzip() is None
            raw = z.read('result.csv')
    reader = csv.DictReader(io.StringIO(raw.decode('utf-8-sig')))
    assert reader.fieldnames == HEADERS, (str(path), reader.fieldnames)
    rows = list(reader)
    ids = [r['sample_id'] for r in rows]
    values = np.array([[float(r[k]) for k in HEADERS[1:]] for r in rows])
    assert len(rows) == len(set(ids)) == 322
    assert np.isfinite(values).all() and (values > 0).all()
    return values, ids, dict(path=str(path), csv_sha256=sha(raw), zip_sha256=zip_sha,
                            rows=322, headers=HEADERS, finite_positive=True)

def canonical(events):
    out = []
    for e in events['events']:
        candidates = e.get('artifact_candidates', [])
        out.append(dict(candidate=e['candidate'], score=e['score'],
                        wmape_iron=e.get('wmape_iron'), wmape_time=e.get('wmape_time'),
                        phase='early', date=e.get('recorded_at'),
                        artifact_date=e.get('artifact_date'), feedback_recorded_date=e.get('feedback_recorded_date'),
                        split=e.get('split', 'synthetic_round2_v2'),
                        receipt_sources=e['receipt_sources'], binding_level=e['binding_level'],
                        artifact=candidates[0] if candidates else None,
                        artifact_alternatives=candidates[1:],
                        included_in_bound_history=bool(candidates),
                        direct_receipt=e['binding_level'] != 'secondary_report_only_unbound',
                        unresolved=e.get('unresolved', []), conflicts=e.get('conflicts', [])))
    return out

def context_events():
    old = json.loads((PRIOR / 'SUBMITTED_HISTORY_AUDIT.json').read_text('utf-8-sig'))
    downloads = Path(r'C:\Users\huani\Downloads')
    paths = {
        'IronK3p5_x_W07bTrainCal': downloads / '92e58bfb-91cc-49d7-b005-1bebe4090440_求放过-bf-tap-predict-round2.zip',
        'T2W07b_TrainCal': downloads / '2494b5ae-7022-4069-991d-cf35422b97d9_求放过-bf-tap-predict-round2.zip',
        'narrow_c41': downloads / 'dc1e2532-877f-4531-99a2-0c94d9c433db_求放过-bf-tap-predict-round2.zip',
        'IronK3p5_Parameter': downloads / '7bf9159a-894d-45f0-8d28-be99e973bc05_求放过-bf-tap-predict-round2.zip',
        'deep_c238': Path(r'D:\AI+钢铁\research\five_candidates_20260930\packages\02_deep_c238_Rebuilt\求放过_bf_tap_predict_round2.zip'),
        'E235_WarmExpertSharpness': ROOT.parent / '20261002_until22/user_requested_E235/package/求放过_bf_tap_predict_round2.zip',
        'E217_CorrectedPooledControl': ROOT.parent / '20261002_until22/user_requested_more_candidates/packages/E217_CorrectedPooledControl/求放过_bf_tap_predict_round2.zip',
    }
    out = []
    for e in old['submissions']:
        artifact = dict(path=str(paths[e['identity']]), zip_sha256=e['zip_sha256'], csv_sha256=e['csv_sha256'])
        out.append(dict(candidate=e['identity'], score=e['score'], wmape_iron=e['iron_wmape'],
                        wmape_time=e['time_wmape'], phase='late', date=None,
                        split='synthetic_round2_v2', receipt_sources=[
                            dict(path=str(PRIOR / 'SUBMITTED_HISTORY_AUDIT.json'), sha256=sha((PRIOR / 'SUBMITTED_HISTORY_AUDIT.json').read_bytes()),
                                 user_context=e['source'], source_kind='direct_human_receipt_and_named_attached_or_delivered_file')],
                        artifact=artifact, binding_level='prior_live_content_binding_to_user_named_file',
                        included_in_bound_history=True, direct_receipt=True,
                        unresolved=[], conflicts=[]))
    c063 = Path(r'D:\AI+钢铁2\releases\recommended_five_20261001\01_C063_Bilinear\求放过_bf_tap_predict_round2.zip')
    out.append(dict(candidate='C063_Bilinear', score=96.5076, wmape_iron=.035057, wmape_time=.034791,
                    phase='late', date=None, split='synthetic_round2_v2',
                    receipt_sources=[dict(source_kind='direct_human_context',
                                         quote='你给的第一个：...wmape_iron=0.035057, wmape_time=0.034791...总得分96.5076')],
                    artifact=dict(path=str(c063), zip_sha256='4b4f78520ff146196e81d143acca2614e8028effdc8b6d6ed9a2f75518093eb4',
                                  csv_sha256='a938b5f777d4ca0935a4296cb15d64257ba3a07fb93a5a59a25dfdfdd53f9f0c'),
                    binding_level='first_recommended_file_association_to_direct_human_receipt',
                    included_in_bound_history=True, direct_receipt=True, unresolved=[],
                    conflicts=['A later archive incorrectly attributes 96.5134 to this SHA; direct user receipt says 96.5076. Do not overwrite it.']))
    screenshot = Path(r'C:\Users\huani\AppData\Local\Temp\codex-clipboard-6b3a7176-c4e1-4458-873f-43d091d55cf5.png')
    out.append(dict(candidate='Unresolved_96.5134', score=96.5134, wmape_iron=None, wmape_time=None,
                    phase='late', date='2026-10-02T00:03:00+08:00_as_shown_on_user_screenshot',
                    split='synthetic_round2_v2', receipt_sources=[dict(source_kind='user_supplied_leaderboard_screenshot',
                       path=str(screenshot), sha256=sha(screenshot.read_bytes()) if screenshot.exists() else None,
                       quote='求放过, AIC-2026-53177580, 96.5134; file identity not supplied')],
                    artifact=None, binding_level='reported_score_only_file_identity_unresolved',
                    included_in_bound_history=False, direct_receipt=True,
                    unresolved=['Exact submitted ZIP/CSV identity missing; conflicting C063 attribution rejected.'], conflicts=[]))
    return out

def width_stats(values):
    width = values.max(axis=0) - values.min(axis=0)
    return {name: dict(min=float(width[:, j].min()), median=float(np.median(width[:, j])),
                       mean=float(width[:, j].mean()), p95=float(np.quantile(width[:, j], .95)),
                       max=float(width[:, j].max())) for j, name in enumerate(('iron', 'time'))}

def group_summary(names, predictions):
    p = np.stack([predictions[n] for n in names])
    unique = [len({sha(np.round(x[:, j], 8).astype('<f8').tobytes()) for x in p}) for j in range(2)]
    return dict(event_count=len(names), candidates=names,
                distinct_prediction_matrices_at_8_decimal_places=len({sha(np.round(x, 8).astype('<f8').tobytes()) for x in p}),
                distinct_iron_and_time_columns_at_8_decimal_places=unique,
                interval_width_original_csv_units=width_stats(p),
                coverage_of_hidden_truth='unknown; hidden labels unavailable',
                scores_used_to_fit_anything=False)

def main():
    early = json.loads((ROOT / 'partials/early.json').read_text('utf-8-sig'))
    middle = json.loads((ROOT / 'partials/middle.json').read_text('utf-8-sig'))
    events = canonical(early)
    for e in middle['entries']:
        r = e['official_receipt']
        events.append(dict(candidate=e['candidate'], score=r['score'], wmape_iron=r['wmape_iron'],
                           wmape_time=r['wmape_time'], phase='middle', date=e.get('date'),
                           split=e['split'], receipt_sources=e['sources'], artifact=e.get('artifact'),
                           artifact_alternatives=e.get('possible_artifacts', []),
                           binding_level=e['binding_level'], included_in_bound_history=e.get('strict_history_eligible', False),
                           direct_receipt=True,
                           unresolved=e.get('missing', []) or ([e['confidence_caveat']] if not e.get('strict_history_eligible', False) else []),
                           conflicts=[]))
    events += context_events()
    assert len({e['candidate'] for e in events}) == len(events)
    reference = Path(middle['validation_reference']['path'])
    assert sha(reference.read_bytes()) == middle['validation_reference']['sha256']
    ids = [row['sample_id'] for row in csv.DictReader(reference.open('r', encoding='utf-8-sig', newline=''))]
    predictions = {}
    for i, e in enumerate(events, 1):
        e['event_id'] = f'H{i:03d}'
        if e.get('wmape_iron') is not None and e.get('wmape_time') is not None:
            rounded_formula = 100 - 50 * (e['wmape_iron'] + e['wmape_time'])
            assert abs(rounded_formula - e['score']) <= .00011, (e['candidate'], rounded_formula, e['score'])
            e['displayed_wmape_formula_consistent_with_reported_score'] = True
        if not e['included_in_bound_history']:
            continue
        artifact = e['artifact']
        path = artifact.get('path') or artifact.get('artifact_path')
        p, current_ids, meta = read_artifact(path)
        assert current_ids == ids, e['candidate']
        assert meta['csv_sha256'] == artifact['csv_sha256'], e['candidate']
        if artifact.get('zip_sha256') and meta['zip_sha256']:
            assert artifact['zip_sha256'] == meta['zip_sha256'], e['candidate']
        meta['official_test_id_order_verified'] = True
        e['checked_artifact'] = meta
        predictions[e['candidate']] = p
    remote = json.loads((ROOT / 'GITHUB_HISTORY_READ.json').read_text('utf-8-sig'))
    remote_by_identity = {}
    for doc in remote['documents']:
        key = (doc['path'], doc['git_blob_sha'])
        if key not in remote_by_identity:
            remote_by_identity[key] = {k: v for k, v in doc.items() if k not in ('text','branch','commit')}
            remote_by_identity[key]['observed_at_refs'] = []
        remote_by_identity[key]['observed_at_refs'].append(dict(branch=doc['branch'],commit=doc['commit']))
    remote_sources = list(remote_by_identity.values())
    direct = [e for e in events if e['direct_receipt']]
    unresolved = [e for e in events if not e['included_in_bound_history']]
    strict = list(predictions)
    previous = [e['identity'] for e in json.loads((PRIOR / 'SUBMITTED_HISTORY_AUDIT.json').read_text('utf-8-sig'))['submissions']]
    without_outlier = [n for n in strict if n != 'MDV2_Attention_Dual_1p5_322']
    later = [e['candidate'] for e in events if e['included_in_bound_history'] and e['phase'] in ('middle','late')]
    conservative = [n for n in later if n != 'unc_s125_k175']
    groups = {label: group_summary(names, predictions) for label, names in (
        ('previous_seven', previous), ('all_bound_history', strict),
        ('all_bound_except_known_attention_failure', without_outlier),
        ('post_MDV2_submitted_history', later), ('post_MDV2_except_unc_greedy_failure', conservative))}
    best = max(direct, key=lambda e: e['score'])
    anchor = predictions['E235_WarmExpertSharpness']
    disagreement = []
    for e in events:
        n = e['candidate']
        if n not in predictions:
            continue
        delta = predictions[n] - anchor
        disagreement.append(dict(candidate=n, reported_score=e['score'],
            mean_signed_delta_from_E235=delta.mean(axis=0).tolist(),
            mean_absolute_delta_from_E235=np.abs(delta).mean(axis=0).tolist(),
            above_E235_fraction=(delta > 1e-8).mean(axis=0).tolist(),
            below_E235_fraction=(delta < -1e-8).mean(axis=0).tolist()))
    result = dict(checked_at_beijing=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        scope='Recovered historical scored versions/events; not a complete official-account export',
        counts=dict(all_recovered_score_records=len(events), direct_or_human_receipt_records=len(direct),
                    secondary_report_only_records=len(events)-len(direct),
                    content_bound_prediction_records=len(predictions), unbound_or_ambiguous_records=len(unresolved)),
        best_user_reported=dict(candidate=best['candidate'], score=best['score'],
                                wmape_iron=best['wmape_iron'], wmape_time=best['wmape_time']),
        events=events, unresolved_records=[dict(candidate=e['candidate'], score=e['score'],
                     binding_level=e['binding_level'], reason=e['unresolved']) for e in unresolved],
        excluded_unscored=early['not_counted_as_actual_scored_submissions'] + middle['excluded_unsubmitted_examples'],
        excluded_preliminary_files=early.get('excluded_attachment_schema_or_non322', []),
        remote_heads=[{k: v for k,v in x.items() if k != 'matched_paths'} for x in remote['inventories']],
        remote_counts=dict(branches=len(remote['inventories']),
                           receipt_document_occurrences=len(remote['documents']),
                           unique_git_blobs=len({x['git_blob_sha'] for x in remote['documents']})),
        remote_source_documents=remote_sources, source_hashes=dict(
             early_report=sha((ROOT/'partials/early.json').read_bytes()),
             middle_report=sha((ROOT/'partials/middle.json').read_bytes()),
             prior_seven_audit=sha((PRIOR/'SUBMITTED_HISTORY_AUDIT.json').read_bytes()),
             official_id_reference=sha(reference.read_bytes())),
        groups=groups, per_model_aggregate_disagreement=disagreement,
        hidden_labels_read_or_inferred=False, official_score_fitting=False,
        new_training=False, new_submission_predictions=False, old_directories_modified=False,
        methodological_limits=[
            'Repeated documentation of the same candidate+receipt is merged, not counted as additional uploads.',
            'Preliminary 335-row files and unscored exported candidates are excluded.',
            'A known prediction artifact plus contemporaneous receipt is not a platform-issued upload hash.',
            'Min-max span is model disagreement, not a calibrated interval for hidden truth.',
            'An anchor inside its own history envelope is tautological and not evidence of truth coverage.',
            'Aggregate WMAPE scores do not reveal which individual rows err high or low.',
            'Including poor historical models widens the span without demonstrating accuracy or coverage.',
            'No official feedback was used to solve or optimize labels, row offsets, blends, or new models.'])
    (ROOT/'COMPLETE_SUBMITTED_HISTORY.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n','utf-8')
    report_lines = [
        '# 复赛已评分历史补全与预测范围审计', '',
        f"核对时间：{result['checked_at_beijing']}。此前 7 个只是后期有明确文件身份的子集，不能代表全部历史。", '',
        f"本次去重找回 **{len(events)} 条复赛成绩记录**：{len(direct)} 条有直接/归档用户回执，另 1 条仅有二级历史报告。**{len(predictions)} 条能绑定现存预测文件**；{len(unresolved)} 条保留歧义，不进入区间计算。不是平台账号完整提交导出，不保证已经找回所有上传。", '',
        f"核对 GitHub 的全部{len(remote['inventories'])}个当前分支，读取{len(remote['documents'])}份相关回执/台账文档（按Git blob去重为{len({x['git_blob_sha'] for x in remote['documents']})}份），以及本地历史归档、用户粘贴的旧上下文、下载目录原 ZIP 与已交付文件。GitHub 多处重复记录只算同一版本一次。初赛335行文件、只生成未评分候选及本地研究round均不充当官方提交。", '',
        '## 找回的成绩记录', '',
        '| ID | 候选/版本 | 用户报告的官方分 | 预测文件可绑定 |',
        '|---|---|---:|---|']
    for e in events:
        report_lines.append(f"| {e['event_id']} | {e['candidate']} | {e['score']:.4f} | {'是' if e['included_in_bound_history'] else '未确定'} |")
    report_lines += ['', '## 全历史与后期子集的差别', '',
        '以下宽度为每一行各模型最大预测减最小预测，再在322行上汇总；单位为原CSV的铁量与时长单位。隐藏测试标签未读取，夹住真值的比例未知。', '',
        '| 集合 | 可绑定记录数 | 不同铁列/时间列（8位小数） | 铁宽度均值 | 时间宽度均值 |',
        '|---|---:|---:|---:|---:|']
    translations = dict(previous_seven='此前7个后期包',all_bound_history='全部可绑定已评分历史',
                        all_bound_except_known_attention_failure='排除94.0391的Attention失败版',
                        post_MDV2_submitted_history='MDV2之后的已评分历史',
                        post_MDV2_except_unc_greedy_failure='后期历史再排除unc贪心失败版')
    for label,g in groups.items():
        w=g['interval_width_original_csv_units']; c=g['distinct_iron_and_time_columns_at_8_decimal_places']
        report_lines.append(f"| {translations[label]} | {g['event_count']} | {c[0]} / {c[1]} | {w['iron']['mean']:.6f} | {w['time']['mean']:.6f} |")
    report_lines += ['', '这次完整集合确实比7个包提供了更多预测分歧，旧的“只有两条铁列”结论只适用于原7包子集。分歧能用于研究哪些结构预测相同、哪些结构改动了样本形状；不能因历史预测落在最大/最小两端就认定真实答案在其中。预测既可能全偏高，也可能全偏低，总分无法判定每行的误差方向。', '',
        '极差Attention版和unc版的敏感性统计单列，是为了区分范围变宽与预测变好。未根据官方回执拟合区间、选择每行答案或生成新候选。应在有标签的训练折上、同划分合法重建这些历史机制，检查分歧与真实误差以及组合收益，不能以全量部署预测替代折内验证。', '',
        '## 仍然不确定的身份', '']
    for e in unresolved:
        report_lines.append(f"- {e['candidate']}＝{e['score']:.4f}：{e['binding_level']}。{'; '.join(e.get('unresolved', []))}")
    report_lines += ['', '两个R20分别记录：纯R20＝96.4753、R20加ProductTime＝96.5038。C063的直接用户回执是96.5076；排行榜96.5134没有可靠ZIP对应，不沿用后续错误归档。最新有明确文件身份的用户报告最佳仍为E235＝96.5136。', '',
        '完整事件、来源文件与哈希、ZIP/CSV指纹及关联强度保存于 COMPLETE_SUBMITTED_HISTORY.json。只发布源码、成绩/哈希与聚合统计；不发布322行预测、标签、原始数据或模型。']
    (ROOT/'HISTORY_REVIEW.md').write_text('\n'.join(report_lines)+'\n','utf-8')
    print(json.dumps(dict(counts=result['counts'], best=result['best_user_reported'],
              groups={k:{x:v for x,v in g.items() if x!='candidates'} for k,g in groups.items()}),ensure_ascii=False,indent=2))

if __name__ == '__main__':
    main()
