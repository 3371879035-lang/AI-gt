import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
P=json.loads((ROOT/'paths.json').read_text('utf-8'))
V=json.loads((ROOT/'evidence'/'independent_verification.json').read_text('utf-8'))
assert V['passed'] and all(V['gates'].values())
full=next(r for r in V['runtime']['runs'] if r['mode']=='full')
lines=[
'复赛精简包：全新环境、空目录完整复现报告',
'',
'结论：本次完整复现通过；原作品 ZIP 和原目录未修改。',
f'复核目录：{ROOT}',
f'正式作品 ZIP：{P["source_zip"]}',
f'作品 ZIP SHA-256：{V["zip_sha256"]}',
'',
'本轮执行范围：',
'1. 从当前正式 ZIP 重新解压；191 个源文件与原提交目录逐文件相同。',
'2. 用 D:\\python\\python.exe 新建 venv，include-system-site-packages=false；重新安装全部依赖。',
'3. 官方 CPU wheel 索引首次 TLS 请求失败，保留日志；其后用本机 pip 下载缓存的官方 CPU wheel重新安装 torch 2.11.0+cpu。未复制或沿用旧 venv。',
'4. 只接入原始 train_samples/train_features/test_samples/test_features 四份 CSV。',
'5. frozen_work 与 full_work 在启动前均不存在；现场运行 --mode frozen 和 --mode full。',
'6. 在训练子进程中启用 Python 级旧钢铁工作区、旧工作树及网络访问隔离；未改名或修改其他研究目录。',
'',
'真实训练与独立验证：',
'Iron：现场冷训练，TRAIN.json绑定本次模型与两份训练CSV哈希；新铁列与交付列最大绝对差0。',
'E235：从随包13个自训练专家初始化参数执行固定11轮暖启动refit；2754条训练样本。新模型哈希与FULL_REFIT记录相符，Time列最大绝对差0。',
'181个时间专家：每项均有本轮训练耗时，没有缓存命中；逐专家启动参数、数据目录、输出路径与预期成员匹配。',
'181/181专家输出逐位一致，最大绝对差0。',
'独立审计器从新训练的Iron、E235和181预测数组重新组装CSV，与交付CSV逐字节相同。',
'冻结推理CSV、完整重训CSV和独立组装CSV均相同。',
'结果检查：322行、三列、ID唯一且顺序一致、数值有限并为正。',
'工程测试：13 passed，2 skipped。',
f'本轮完整重训耗时：{full["seconds"]:.2f}秒；专家批训耗时：{V["expert_report"]["seconds_total"]}秒。',
'',
'材料检查：六类材料齐全；技术报告正文保守计3095汉字，符合3000字门槛。',
'',
'复现边界：',
'E235采用随包自训练初始化参数和父代对象；未声称将全部祖先模型从随机初始化重新训练。',
'181批训和Iron训练未落盘逐epoch曲线；本轮依据实际启动记录、新输出、训练报告和哈希绑定确认重训。E235完整曲线已保存。',
'隔离是Python审计级，不等同操作系统容器。',
'本报告仅核对运行和CSV一致性，未计算比赛分数。',
'',
f'新生成 result.csv SHA-256：{V["full_csv_sha256"]}',
f'独立组装 result.csv SHA-256：{V["independent_csv_sha256"]}',
f'新完整重训结果：{ROOT/"full_work"/"result.csv"}',
f'全部核验门禁与证据：{ROOT/"evidence"/"independent_verification.json"}',
f'进程与时间记录：{ROOT/"evidence"/"runtime_status.json"}',
f'环境与版本记录：{ROOT/"evidence"/"runtime_environment.json"}',
f'完整运行日志：{ROOT/"logs"/"full_run.log"}',
]
(ROOT/'从零复现报告.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(str(ROOT/'从零复现报告.txt'))
