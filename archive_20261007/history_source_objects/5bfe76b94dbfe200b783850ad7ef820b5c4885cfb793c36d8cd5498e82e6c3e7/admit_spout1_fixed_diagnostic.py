import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HOME = ROOT / 'spout1_pool141_no_alignment_v1'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
support_path = ROOT / 'deepseek_revision_audit_20261003/acceptance_3dfcdacf45d5/SOURCE_LAWFULNESS_SUPPORT.json'
assert sha(support_path) == '8d0a4d8f4419ce68319809b400aff6f08d68afd40fd4046b089e305e68d31249'
support = json.loads(support_path.read_text(encoding='utf-8'))
assert support['all_141_member_tags_match_declared_generator_variants']
assert support['member_count'] == 141 and not support['unmatched_members']
qa_path = HOME / 'ROOT_ARTIFACT_QA.json'
assert sha(qa_path) == '799ec2cc2650bc906472d368b920f0dbf928c50899a9b5ecd371bac966487187'
qa = json.loads(qa_path.read_text(encoding='utf-8'))
recipe = json.loads((HOME / 'RECIPE.json').read_text(encoding='utf-8'))
assert sha(HOME / 'RECIPE.json') == '105033127728242b18c129e25746975944b61f15db92bb46564b438e2ac931ea'
assert sha(HOME / 'decode_fixed_route.py') == 'f64df66789026c6d88bb75480b27c4c9bef03850538fd2e3712cefa1a4559f14'
mapping = {
    'train_samples.csv': ROOT.parent.parent / '复赛_train/train_samples.csv',
    'train_features.csv': ROOT.parent.parent / '复赛_train/train_features.csv',
    'test_samples.csv': ROOT.parent.parent / '复赛_test/test_samples(1).csv',
    'test_features.csv': ROOT.parent.parent / '复赛_test/test_features(1).csv',
}
source_data = support['generation_form_and_fit_scope']['physical_data_current_refs']
data_receipts = {}
for name, path in mapping.items():
    digest = sha(path)
    assert digest == source_data[name]['sha256']
    assert sha(source_data[name]['path']) == digest
    data_receipts[name] = {'current_official_path': str(path), 'sha256': digest, 'thirdparty_declared_current_data_exact': True}
source_dir = HOME / 'source_provenance_current'
assert not source_dir.exists()
source_dir.mkdir()
refs = dict(support['actual_generators_identified'])
scope = support['generation_form_and_fit_scope']
refs.update({'distribution_x.py': scope['model_source'], 'data_io.py': scope['data_loader'], 'base_recipe.json': scope['base_recipe']})
for name, ref in refs.items():
    assert sha(ref['path']) == ref['sha256']
    target = source_dir / name
    shutil.copyfile(ref['path'], target)
    assert sha(target) == ref['sha256']
shutil.copyfile(support_path, source_dir / 'SOURCE_LAWFULNESS_SUPPORT.json')
package = HOME / 'package'
assert not package.exists()
package.mkdir()
src = Path(qa['outputs'][0]['path'])
target = package / src.name
shutil.copyfile(src, target)
assert sha(target) == '1e2f6de020fb3dd448c437adb5f6151c1121ce25eba204ca5b305b41a06f6344'
receipt = {
    'schema': 'root_fixed_spout1_diagnostic_admission_v1',
    'at_utc': datetime.now(timezone.utc).isoformat(),
    'status': 'one_fixed_cached_function_diagnostic_ready_not_officially_submitted',
    'source_lawfulness_support': {'path': str(support_path), 'sha256': sha(support_path)},
    'root_reviewed_actual_current_generators': True,
    'all_141_declared_family_variant_seed_correspondence_checked': True,
    'current_training_and_query_input_files_byte_exact_official': data_receipts,
    'admission_level': 'Credible current lawful generator support plus independently reproduced fixed cached deployment function; original generation attestations and saved-model replay are not accepted.',
    'original_source_data_runtime_version_signed': False,
    'all_141_model_training_and_saved_weight_replay_accepted': False,
    'upstream_historical_hyperparameter_and_seed_variants_present': True,
    'purely_structural_new_model': False,
    'new_model_training_in_this_diagnostic': False,
    'human_diagnostic_exception': 'Human explicitly authorized one fixed official diagnostic even without score gain, provided feedback informs subsequent direction. This is not a promotion or a pure-structural-breakthrough claim.',
    'artifact_QA': {'path': str(qa_path), 'sha256': sha(qa_path)},
    'package': {'path': str(target), 'zip_sha256': sha(target), 'csv_sha256': qa['outputs'][0]['csv_sha256'], 'bytes': target.stat().st_size, 'rows': 322},
    'freeze': {'path': str(HOME / 'FREEZE.json'), 'sha256': sha(HOME / 'FREEZE.json')},
    'recipe': {'path': str(HOME / 'RECIPE.json'), 'sha256': sha(HOME / 'RECIPE.json')},
    'decoder': {'path': str(HOME / 'decode_fixed_route.py'), 'sha256': sha(HOME / 'decode_fixed_route.py')},
    'human_reported_official_E235_baseline': {'score': 96.5136, 'wmape_iron': 0.035057, 'wmape_time': 0.034671, 'answer_sha256': 'ef2a5fa946f504b39e952c0d27875e0fd563e0800fdeaa6b85ea1dc82bcc03d7'},
    'decision_question': 'With the same synthetic_round2_v2 answer set, does replacing only realspout1 Time by this exact fixed pool improve Time total absolute error versus already submitted E235?',
    'held_exact': {'Iron_rows_literal': 322, 'spout2_Time_rows_literal': 158},
    'changed': {'spout1_Time_rows': 164, 'rule': 'Fixed unweighted mean141. Removed final whole-column mean alignment; no per-row correction, fitted offset or blend-ratio search.'},
    'feedback_interpretation': {
        'identity_gate': 'Require split synthetic_round2_v2,322samples,same answer_sha256 and unchanged IronWMAPE within receipt rounding. Otherwise comparison inconclusive.',
        'higher_than_E235': 'Higher priority for this fixed pool replacement and investigation of its lawful training mechanism; official scalar does not select epochs, weights, offsets or labels.',
        'lower_or_equal_E235': 'Lower priority for this fixed bank replacement; do not infer all spout mechanisms fail or rescue by official-score-driven mixing.',
        'large_score_claim': 'No expected96.52, probability, transferred local gain, new first place, or breakthrough claim.',
        'unidentified_causes': ['which member helps', 'spout semantics generally causal', 'GPU or training budget root cause', 'per-row hidden labels', 'transfer rate from local T2 to E235'],
    },
    'limitations': [
        'Bank includes historical hyperparameter and seed variants; this is not a new pure structural model.',
        'This audit reconstructs the frozen cached output function, not original141 model training/inference or arbitrary new-query prediction.',
        'Actual current generators match141 members and officialdata, but no saved original source/data/orderedID/runtime/modelstate signatures exist for each cache. Credible source support is weaker than exact historical attestation.',
        '141member records are not141 independent algorithms and may include duplicate predictions.',
        'Old reported routed local gain vs reconstructedT2 is not the exact local gain of this new no-final-alignment recipe vsE235.',
        'Historical689 remains development-reused, not a newly independent blind holdout.',
        'Removal applies only to final global alignment; upstream member processing is retained.',
        'QA field names ending seconds are legacy numeric labels only: values are raw tap_time_len target units; physical seconds/minutes were not verified or used for score conversion.',
        'One official aggregate comparison narrows this fixed function replacement only; it does not guarantee a general root-cause diagnosis or a score improvement.',
    ],
    'official_score_known': False,
    'automatic_contest_upload': False,
    'official_feedback_training_or_reward': False,
    'other_processes_or_sources_modified': False,
    'public_rows_models_predictions_csv_zip_published': False,
}
out = HOME / 'ROOT_DIAGNOSTIC_ADMISSION.json'
assert not out.exists()
out.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
text = '''固定诊断候选：SP1_POOL141（只替换第一类出铁口时长）

包内只有result.csv，322行，顺序与当前synthetic_round2_v2一致。
全部铁列和158行spout2时间保留已提交E235原文本；164行spout1时间用固定141成员预测平均。
去掉的是最后的全体均值对齐。未选择混合比例、未拟合新偏移、未逐ID修正。
两个独立进程从冻结输入缓存和配方重解，CSV及ZIP均逐字节一致。本次新增训练0。

重要资格：底层池含历史调参和seed成员；本包属于固定诊断试验，不是纯结构新模型或突破成果。
已找到与全部141成员对应的合法当前训练生成器，其当前数据与官方训练/测试文件SHA完全相同。
但每个缓存的原始生成源版本/输入签名和保存模型状态缺失，未完成141模型从原始数据训练及保存权重推理验收。
能复现缓存预测到本包的函数，不能将此说成141模型完整训练复现或任意新查询可预测。
本地旧T2改善不是E235同折改善，也不是这个去最终对齐版本的精确本地增益。
官方成绩未知，不声称96.52，不声称获胜概率；历史689不是新盲验。

这一次反馈的作用：在同一split/answer身份且铁WMAPE保持一致时，时间WMAPE的变化只来自spout1这164个预测单元格。
改善则提高这一个固定替换方向的研究优先级；不改善则减少对此固定配方的投入。
不根据官方分继续调混合/偏移/epoch，不推隐藏标签，不把一次结果解释成整个类别建模机制成功或失败。

ZIP SHA256: 1e2f6de020fb3dd448c437adb5f6151c1121ce25eba204ca5b305b41a06f6344
CSV SHA256: c9e8ebd60ff41e5dd0b1a280404ba37ef72eba2ef73447ad7b352d2ce5480056
配方及输入清单：RECIPE.json；冻结：FREEZE.json；复现入口：decode_fixed_route.py --output 新的绝对输出目录
使用本地D:\\python\\python.exe -X utf8 -B运行。已有输出目录会拒绝覆盖。
完整资格和反馈判据见ROOT_DIAGNOSTIC_ADMISSION.json。未自动比赛上传。
'''
(HOME / 'README.txt').write_text(text, encoding='utf-8')
print(json.dumps({'admission': str(out), 'admission_sha256': sha(out), 'package': receipt['package'], 'source_replay_level': receipt['admission_level']}, ensure_ascii=False))
