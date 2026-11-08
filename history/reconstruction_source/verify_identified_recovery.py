"""Compare completed independent fits and preserve their reproducible sources."""
from pathlib import Path
from decimal import Decimal
import csv,json,shutil

if __name__=='__main__':
    project=Path(__file__).resolve().parent
    root=Path('D:/AI钢铁/C17_rebuild/identified_seed170104_20261102')
    primary=root/'full_model/result.csv';repeat=root/'full_model_repeat/result.csv';reload=root/'full_model/reloaded.csv'
    assert primary.read_bytes()==repeat.read_bytes()
    assert primary.read_bytes()==reload.read_bytes()
    def read(path):
        with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.reader(f))[1:]
    predicted=read(primary);reference=read(project/'reference_c17.csv')
    assert len(predicted)==len(reference)==548
    assert [r[0] for r in predicted]==[r[0] for r in reference]
    deltas=[[abs(Decimal(p[j])-Decimal(r[j])) for p,r in zip(predicted,reference)] for j in [1,2]]
    metrics=[dict(mean_absolute=str(sum(d)/len(d)),maximum_absolute=str(max(d)),exact_values=sum(v==0 for v in d)) for d in deltas]
    record=dict(rows=548,independent_R17_training_csv_bytes_identical=True,
        fresh_model_reload_csv_bytes_identical=True,original_csv_bytes_identical=primary.read_bytes()==(project/'reference_c17.csv').read_bytes(),
        iron_tons=metrics[0],time_minutes=metrics[1],
        time_mean_difference_seconds=str(sum(deltas[1])/548*60),time_maximum_difference_seconds=str(max(deltas[1])*60),
        csv_used_for_method_diagnosis=True,csv_used_as_training_labels=False,
        recovered_direction_vectors_used_in_training=False,base='original saved R16; all three R17 modules refitted',
        all_548_rows_both_columns_within_1e_6=all(a<=Decimal('1e-6') and b<=Decimal('1e-6') for a,b in zip(*deltas)))
    (root/'verification.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),'utf-8')
    snapshot=root/'source_snapshot';snapshot.mkdir()
    for name in ['fit_identified_round17.py','replay_rng_state.py','trace_cubic.py','whitened_cubic.py',
                 'rebuilt_modules.py','layout_curvature.py','curvature_arithmetic.py','restored_curvature.py',
                 'runtime.py','rng_state_recovery.py','fast_trace_screen.py','predict_round17.py',
                 'refit_identified_base.py','diagnose_identified_base.py','verify_identified_recovery.py']:
        shutil.copy2(project/name,snapshot/name)
    settings=json.loads(Path('D:/AI钢铁/C17_rebuild/history_stationarity_20261102/config_normalized_605.json').read_text('utf-8'))
    settings['cubic']=json.loads((root/'cubic_config.json').read_text('utf-8'))
    (root/'all_module_settings.json').write_text(json.dumps(settings,indent=2),'utf-8')
    text=f'''本次恢复结果

方法：将已有 CSV 逆推方向用于离线识别训练方法和随机种子，随后独立使用 2754 条原训练标签重训 R17。
训练过程没有读取原 CSV，没有加载逆推方向作为初始化或权重。

定位到 seed=170104、12 列响应坐标、default_rng 正态归一化起点、每阶段 3 个起点、连续随机流、L-BFGS-B、最多 25 步。
三段实际停止步数 17/25/23，状态 true/false/true，与原训练记录一致。
35165 个已经从标签训练的首段方向中，此配置距逆推诊断方向 3.3375851980778936e-9；第二近为 8.358191461540808e-5。

保留原 R16，重训全部 R17 模块后的 548 行差值：
铁量平均 {metrics[0]['mean_absolute']} 吨，最大 {metrics[0]['maximum_absolute']} 吨，原 10 位小数完全相同 {metrics[0]['exact_values']}/548。
时长平均 {record['time_mean_difference_seconds']} 秒，最大 {record['time_maximum_difference_seconds']} 秒，原 10 位小数完全相同 {metrics[1]['exact_values']}/548。
重复训练与首次训练导出的 CSV 逐字节一致；独立重载模型预测逐字节一致。
尚未达到与历史 CSV 全部数值完全一致。

主要文件：
full_model/model.joblib、full_model/result.csv、full_model/comparison.csv
full_model_repeat/result.csv、verification.json、all_module_settings.json

R16 冷重训另存 cold_r16，接续 R17 的结果另存 cold_full_model。
全链路冷重训相对历史 CSV 的平均差：铁量 0.006046563411131062 吨，时长 0.19712908873357674 秒。
R16 冷重训差异在 R8/R12 层已经出现，不能归因于 R17 随机初始化。组件对照见 cold_r16/component_differences.json。
标准化 epsilon、归一化 epsilon、残差分母 epsilon、低阶投影求解器均已进行了有限对照，没有找出同时解释三个原始目标值的变体。
先前候选全部保留。

重训入口：D:\\AI钢铁\\round17_retrained_log_constraints\\fit_identified_round17.py
预测入口：D:\\AI钢铁\\round17_retrained_log_constraints\\predict_round17.py
Python：D:\\AI钢铁\\交付\\R00_R18_逐版复现\\.venv\\Scripts\\python.exe
从上述代码目录执行：
python fit_identified_round17.py --cubic-config "{root / 'cubic_config.json'}" --output "一个新的候选目录"
python predict_round17.py --model "新候选目录/model.joblib" --output "新候选目录/result.csv"

source_snapshot 保存本次相关源文件快照，R16 历史依赖继续使用原项目 base16 目录。
'''
    (root/'本次恢复结果.txt').write_text(text,'utf-8')
    print(json.dumps(record,ensure_ascii=False,indent=2))
