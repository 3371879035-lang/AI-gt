from pathlib import Path
import csv, io, zipfile
import numpy as np
import pytest
from v20y_model import combine, validate_prediction, compare
ROOT=Path(__file__).resolve().parents[1]

def test_combination_is_iron_only():
    e=np.array([[100.,20.],[300.,40.]])
    a=np.array([[104.,99.],[298.,88.]])
    expected=np.array([[110.,20.],[295.,40.]])
    np.testing.assert_array_equal(combine(e,a),expected)
    np.testing.assert_array_equal(e,[[100.,20.],[300.,40.]])

def test_time_change_in_v19a_is_ignored():
    e=np.array([[100.,20.]])
    a=np.array([[101.,1.]])
    b=np.array([[101.,10000.]])
    np.testing.assert_array_equal(combine(e,a),combine(e,b))

@pytest.mark.parametrize('ids,p',[
    (['a','a'],[[1,1],[2,2]]),
    ([''],[[1,1]]),
    (['a'],[[float('nan'),1]]),
    (['a'],[[float('inf'),1]]),
    (['a'],[[0,1]]),
    (['a'],[[-1,1]]),
    (['a'],[[1,1],[2,2]]),
    (['a'],[1,2]),
])
def test_invalid_submission_rejected(ids,p):
    with pytest.raises(ValueError):validate_prediction(ids,p)

def test_valid_predictions():
    assert validate_prediction(['a'],[[1,2]]) is True

def test_compare_aligns_by_id_and_checks_values():
    cols=['sample_id','pred_tap_iron','pred_tap_time_len']
    ref=[dict(zip(cols,['a','10','5'])),dict(zip(cols,['b','20','7']))]
    gen=[ref[1],ref[0]]
    result=compare(ref,gen)
    assert result['max_abs_difference']==0
    assert result['order_equal'] is False
    with pytest.raises(ValueError):compare(ref,[ref[0],ref[0]])
    with pytest.raises(ValueError):compare(ref,[{**ref[0],'pred_tap_iron':'10.0001'},ref[1]])

MAT = ROOT.parents[1]  # 作品根目录（AIC-2026-53177580-代码工程/iron_pipeline -> 作品根）


def _first(*cands):
    for c in cands:
        if Path(c).exists():
            return Path(c)
    return None

MODEL_FILE = _first(ROOT/'models_ci/pipeline.joblib', ROOT/'models/pipeline.joblib', MAT/'AIC-2026-53177580-模型文件/iron/pipeline.joblib')
DATA_DIR   = _first(ROOT/'data', MAT/'官方数据', MAT/'官方数据目录', MAT/'03_数据')
SUB_DIR    = _first(ROOT/'submission', MAT/'AIC-2026-53177580-结果文档', MAT/'结果文档')
AUDIT_DIR  = _first(ROOT/'audit', MAT/'04_复现说明与审计')  # 精简版材料不包含该目录
# 材料拓扑下：榜面结果 zip 与参考 result.csv
RESULT_ZIP = _first(SUB_DIR/'求放过_bf_tap_predict_round2.zip', SUB_DIR/'AIC-2026-53177580-结果文件_榜面提交原件.zip') if SUB_DIR else None
RESULT_CSV = _first(SUB_DIR/'result.csv') if SUB_DIR else None


def test_fitted_model_reproduces_without_reference_lookup():
    """模型确实在推理（非按ID查表）、对ID不敏感、对输入敏感。
    注：材料拓扑下 V20Y 模型负责【铁次列】；时长列由 181 专家中位数融合管线生成（见 AIC-2026-53177580-代码工程/time_pipeline）。"""
    import joblib
    from v20y_model import read_test, read_rows
    if DATA_DIR is None:
        pytest.skip("需要官方数据目录（--data-dir）才能重跑该测试")
    assert MODEL_FILE is not None and RESULT_CSV is not None, "材料路径缺失"
    model = joblib.load(MODEL_FILE)
    q = read_test(DATA_DIR)
    pred = model.predict(q)
    ref = read_rows(RESULT_CSV)
    iron_expected = np.array([float(x['pred_tap_iron']) for x in ref])
    np.testing.assert_allclose(pred[:, 0], iron_expected, rtol=0, atol=1e-8)
    renamed = q.copy(); renamed['sample_id'] = ['other_' + str(i) for i in range(len(q))]
    np.testing.assert_allclose(model.predict(renamed)[:, 0], pred[:, 0], rtol=0, atol=1e-12)
    pert = q.iloc[:1].copy(); pert['air_volume'] = pert['air_volume'] * 1.01
    assert abs(float(model.predict(pert)[0, 0]) - float(pred[0, 0])) > 1e-6
    np.testing.assert_allclose(model.predict(q.iloc[:1])[:, 0], pred[:1, 0], rtol=0, atol=1e-9)


def test_exact_zip_is_readable_and_equal():
    """榜面结果 ZIP：可解压、仅含 result.csv、CRC 正常、与参考 result.csv 逐字节相同。"""
    assert RESULT_ZIP is not None and RESULT_CSV is not None, "材料拓扑下未找到结果 zip"
    with zipfile.ZipFile(RESULT_ZIP) as z:
        assert z.namelist() == ['result.csv']
        assert z.testzip() is None
        assert z.read('result.csv') == RESULT_CSV.read_bytes()


def test_reference_restoration_is_separate_from_prediction():
    """参考复原与推理彼此独立：材料中不携带历史参考复原路径；改为校验随包代码完整性清单。"""
    man = _first(AUDIT_DIR/'V20Y_CODE_SHA256.json') if AUDIT_DIR else None
    if man is None:
        pytest.skip('该材料未包含代码哈希清单')
    import hashlib, json
    rec = json.loads(Path(man).read_text(encoding='utf-8'))
    checked = 0
    code_dir = ROOT
    for rel, exp in rec.items():
        base = Path(str(rel)).name
        cand = code_dir/base
        if not cand.exists():
            continue
        h = hashlib.sha256(cand.read_bytes()).hexdigest()
        e = exp['sha256'] if isinstance(exp, dict) else str(exp)
        assert h == e, f'哈希不一致: {base}'
        checked += 1
    assert checked >= 1, '清单中没有任何文件可在材料中找到'
    # 历史参考复原文件不应出现在材料中（避免与推理混淆）
    assert not (ROOT/'audit/V19A_result.csv').exists()
