# 本机 Intel Arc XPU 计算基准（2026-10-03）

Intel Core Ultra 9 185H / Intel Arc 核显可通过 PyTorch 2.11.0+xpu 在本机 Windows 上运行训练计算。隔离依赖均在本目录 deps，仍使用 D:\python\python.exe 启动；全局 PyTorch 后验核验仍是 2.11.0+cpu。没有修改显卡驱动、全局 Python 包、其他 AI 的进程或旧钢铁目录。

官方兼容与安装依据：

- https://www.intel.com/content/www/us/en/developer/articles/tool/pytorch-prerequisites-for-intel-gpu/2-11.html
- https://docs.pytorch.org/docs/main/notes/get_start_xpu.html

安装命令：D:\python\python.exe -m pip install --target 本目录\deps --ignore-installed torch==2.11.0+xpu --index-url https://download.pytorch.org/whl/xpu

复跑命令：D:\python\python.exe -X utf8 -B 本目录\benchmark.py --isolated

基准为随机张量上的前向、MSE、反向和 Adam 步骤，batch=128、输入21维、输出2维。没有读取任何竞赛数据、回执标签或预训练权重，也没有生成比赛候选。数据驻留设备；8步预热后每组3次各30步，记录中位每步耗时。它不包含安装、首次内核初始化、完整数据加载、验证或跨折调度时间，不能等同于端到端研究加速。

| 计算负载 | 单线程CPU | 16线程CPU | XPU FP32 | 对单线程倍率 | 对16线程倍率 |
|---|---:|---:|---:|---:|---:|
| 3层256宽MLP | 2.170 ms | 1.628 ms | 2.267 ms | 0.96倍 | 0.72倍 |
| 2层64维特征Attention | 28.318 ms | 10.680 ms | 7.738 ms | 3.66倍 | 1.38倍 |

同权重、同输入的FP32前向和梯度最大绝对差：MLP分别约3.73e-8、1.49e-8；Attention分别约3.58e-7、3.58e-7。FP16混合精度在这两组均未提升吞吐，且Attention梯度最大绝对差约0.00495，因此不能把其有限梯度简单宣称为数值等价，不建议本任务盲目默认AMP。

驱动报告约16.9GB可寻址设备内存，属于核显共享系统内存，不是独立16GB显卡。当前结果支持优先对计算较重的Attention/多步学习机制做设备迁移与实际数据profile，不支持把所有小模型改GPU，也不证明只扩大网络或延长训练就能提升泛化/官方成绩。CPU多线程与GPU的并行应共同计入整机资源，不能每worker都开启16线程。

第一次隔离尝试发生在pip目标目录完成搬移之前，实际退回全局CPU版，已保存为INVALID_INSTALL_IN_PROGRESS_CPU_FALLBACK.json并标无效。现已加入必须从隔离目录加载torch的断言，正确重跑已完成10组CPU/XPU对照；无效尝试不计入GPU结果。

逐组聚合记录与源码SHA256见GPU_MEASUREMENTS.json。原始基准报告只含汇总数值，不含逐行数据或模型权重。本轮没有新的竞赛训练结果。
