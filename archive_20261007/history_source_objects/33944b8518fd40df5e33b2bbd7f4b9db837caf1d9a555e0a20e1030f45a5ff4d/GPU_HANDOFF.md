# CPU→GPU 迁移审计（20261003_until11）

审计时间UTC：2026-10-02T21:12:14.792575+00:00。只读取当前会话及其冻结依赖，新增文件仅在 gpu_handoff。没有租GPU、联系云主机、调用收费API、启动训练或修改任何进程；没有检查另一AI的gpu_probe或远程任务。

**当前没有新的已验证候选。** GPU可以改善部分计算吞吐，但现有结果不支持将平台期归因于算力不足，也不支持把训练误差下降当成比赛收益。迁移和未来研究是待执行步骤。

root/results当前有84个completed运行；CURRENT_STATE较早快照仍记80，采用结果/状态文件实际计数。运行耗时中位18.209秒，最大173.487秒，77/84少于60秒，总worker耗时2370.455秒。此字段包含selection、refit、准备和保存；不能称纯训练时长、CPU time或墙钟总研究时间。嵌套bounded smoke未重复计入。

| 模块 | 完成数 | worker秒中位 | worker秒最大 | selected epoch中位 | epoch0数 | 实际selection尝试epoch中位 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| attention_equilibrium_pc.py | 4 | 84.963 | 125.245 | 60.5 | 0 | 82.5 |
| common_exp_decoder.py | 6 | 5.232 | 7.243 | 4.0 | 0 | 29.0 |
| common_hidden_decoder.py | 6 | 14.813 | 22.361 | 5.5 | 0 | 30.5 |
| full19_decoder.py | 6 | 30.368 | 34.025 | 0.5 | 3 | 10.5 |
| hidden_innovation_supervision.py | 8 | 8.943 | 10.260 | 0.5 | 4 | 12.0 |
| history_models.py | 12 | 31.272 | 173.487 | 35.0 | 0 | 60.0 |
| paired_decoder.py | 6 | 14.314 | 14.866 | 0.0 | 5 | 5.0 |
| paired_local_affine.py | 4 | 22.858 | 26.284 | 56.0 | 0 | 81.0 |
| pressure_lad_child.py | 6 | 4.643 | 7.315 | 25.5 | 0 | 35.0 |
| rate_solved_first.py | 8 | 17.684 | 56.487 | 1.0 | 3 | 46.0 |
| target_separable_local_affine.py | 4 | 27.781 | 29.177 | 80.5 | 0 | 105.5 |
| warm_full_function.py | 10 | 26.271 | 32.177 | 1.0 | 0 | 21.0 |
| world_decoder.py | 4 | 48.131 | 53.625 | 0.0 | 4 | 2.5 |

selected epoch表示内部选择保留的checkpoint；frozen control的0/1可能只是原函数，不是训练不足。完整每job seed/config/selected_settings、曲线hash、模型hash和源码hash在配套JSON，均无行级标签、预测或索引。

B08完整13分支曾出现有限步Adam导致fit风险爆涨；恢复实际full19函数并加入当前fit协方差方向及真实完整风险接受规则后，数值爆涨已修复，真实参数移动及fit下降可见。full19 block仍相对W07损失0.00908996/0.00651789，cross dev0损失0.01675943、dev1选epoch0。修复数值问题并没有得到泛化收益。

B12 world学到了OOF fit下降，dev0/dev1 learned均试到epoch5并选epoch0，与对应frozen world输出相同。静态委员会相对强W07差值−0.00419609/+0.00334061；dev1的正值来自原委员会，不是学习增益。完整19世界与单个full-fit教师不可互换。

- attention_equilibrium_pc.py, mechanism_core.py, warm_full_function.py, common_hidden_decoder.py：PyTorch joint bodies/Attention/batched differentiable solves and repeated forward-backward work can benefit after device port; measured speedup unknown；small data/batches and CPU teacher/baseline preparation may dominate; selected early epochs or query decline persist。
- full19_decoder.py, paired_decoder.py, world_decoder.py, fit_metric_update.py：19-expert feature extraction or world serving matrices may benefit, especially repeated teacher evaluation；frozen-body decoder/full-fit line search are small; SciPy FP64 covariance remains CPU; static basis/798parameter world learner alone unlikely major accelerator workload。
- history_models.py, pressure_lad_child.py：torch inference/iterative optimization segments can be ported；numpy least squares, preprocessing/tree/baseline preparation and small low-dimensional convex jobs remain CPU; these rejected recipes do not justify greater compute by themselves。

迁移按以下顺序，所有执行均在之后获得主机与研究授权后进行：

1. Use a new isolated destination. This audit has not rented, contacted or occupied any GPU host. User supplies/authorizes the host and later research scope; no other AI gpu_probe/remote task was inspected.
2. Copy only current-session lawful assets needed by chosen job: frozen snapshots/<source_hash_prefix>/ complete contents, original jobs/config/seed, data/dataset.npz, protocol.json, parents_w07 for matching folds, warm_experts source/weights/manifests; private assets must not enter public GitHub or aggregate handoff.
3. For full19/paired/world also retain line_parent_audit/full19/cache and honest_information/teacher_world/cache, actual canonical model joblib/CatBoost/pt artifacts, FIT.json/ARTIFACT_MANIFEST.json and runtime source tree; snapshot bindings.json/world_bindings.json/component_hashes.json and four fit_components.npz. World checkpoint needs the real three teacher worlds, not just a full-fit teacher replacement.
4. Inventory every absolute path reachable from stage/world bindings; preserve content hashes of checkpoints, source, FIT identity and data. Rebase only root/path fields inside private bindings, job root/source_directory, warm manifests and serialized binding objects. Record old/new binding hashes and path map as relocation provenance; unchanged model/data/source-content hashes remain the authority. Do not silently weaken source/hash assertions.
5. Worker API is module.fit_predict(config,x_fit,y_fit,parent_fit,x_query,parent_query,names,seed,selection_y=inner_y) for internal selection; outer refit passes selected_settings and no outer query labels. Keep exact selection_train_idx/selection_valid_idx/train_idx/valid_idx and OOF teacher row-exclusion. Preprocessing/fit metric/basis/memory/calibration use current fit only.
6. 13 warm Time experts are a representation subset, not full19 W07. Complete19 retains original coefficients summing0.65 plus actual X-to-baseline Time weight0.35, calibration trace and actual Iron baseline. Do not substitute cached query parent outputs for the real serving function.
7. Preserve seed, max_epochs horizon, patience, batch/order/objective and selected epoch controls when benchmarking. No query targets or official receipt used to choose learning rates/steps/architecture/precision/tolerance. New structural research requires a separate frozen hypothesis, exact control and independent confirmation; do not enlarge rejected recipes into seed grids.
8. Port modules/tensors/buffers/optimizer state, masks/indices, constants and torch.eye/arange to declared device. Replace output .numpy() with explicit detach().cpu().numpy(); respect float32 expert network and float64 decoder/covariance distinctions. CUDA is not enabled by changing a single device string.
9. Keep SciPy FitCovarianceMetric cho_factor/cho_solve, sklearn/Ridge/Spline preprocessing, CatBoost/joblib baseline semantics on CPU for the first equivalence stage; a GPU solver/CatBoost task_type change is a separate numerical/model implementation experiment. Measure total and accelerator-only time separately, synchronize CUDA only in the later benchmark.
10. Cold-load model in a fresh process with staged sys.path and all exact embedded/external sources; full19/world model.pt is not standalone because constructors resolve canonical baseline and teacher files. Do not assume CPU cold-load reports prove Linux/CUDA portability. Replace hard-coded D:/python/python.exe in test launchers only in a derived relocation/test wrapper; preserve original sources.
11. For a later controlled equivalence run: first CPU prediction reproduction in destination, then same checkpoint CPU vs GPU forward/features/PC energy/K0,K1,K3/positive-finite outputs; verify fit-only gradient direction, accepted-update/nonincrease invariants and same-device save/cold-load equality. Record max/mean physical error, aggregate score error and all accept/reject differences. Existing CPU cold-load is bitwise and 1e-10; initial function migration bound1e-3 is a different check, not permission for arbitrary CPU-GPU drift.
12. Start without AMP/TF32 and preserve FP64 calculations. Acceptance code uses raw-risk slack1e-13; evaluate any GPU acceptance flip before claiming equivalence. Predeclare CPU-GPU engineering tolerances before viewing targets; existing sources contain no validated general CPU-GPU tolerance, so do not silently broaden assertions or advertise bitwise equality. Report seeds/versions/CUDA/GPU/precision/thread settings and checkpoint hashes. Resume refit with preselected epochs, not outer-query tuning.

输入与边界凭证：

| 文件 | 实际SHA256 |
| --- | --- |
| data/dataset.npz | `bb67ba7d846f9f0cd8fb3930b02cdab968a2c7f022ff322d5d8fb2a1d9d28841` |
| data/protocol.json | `f95e0375746ebe7ab5c9f0f6e8837eafcadb4bad50f272b4ee31bba1a7227abd` |
| data/warm_experts/dev0/manifest.json | `fa8a76a6dbb07d3f7beaa4f3bb265b63b16da5a09a9ce31b402b2e8f9c96110b` |
| data/warm_experts/dev1/manifest.json | `02e92f9a42fec5a0162734e82b0899332fa96005cc850ac366e769ae535409d0` |
| data/parents_w07/dev0/metadata.json | `afb9961381bf4cd242349a34146af036590396fc15835583a988b36a54a47434` |
| data/parents_w07/dev0/predictions.npz | `359dd541c0391db5c7c445bae4ca0ef0248e9d73e55cce2ea6db5324c7ad891e` |
| data/parents_w07/dev1/metadata.json | `6c7ef4f4afb39b09f06a2ea9e20d2d60d5509fc4b6deea0178e932fb01e22d33` |
| data/parents_w07/dev1/predictions.npz | `a317ac91f7f6d2cc6a14cea98ba1cd639263018e62384846dbd44c5516dfb79c` |
| data/parents_w07/dev2/metadata.json | `5c4a487d8a266434237a7c8d2db3f3d12f4636ba257cf39f75146ea6936893f7` |
| data/parents_w07/dev2/predictions.npz | `4318151e7a54d0256f5159b67d10c19793eb016ca97e84dcdcb6565a3f501d46` |

以上仅是私有输入hash；原始dataset/parent预测/teacher权重/bindings含敏感训练记录，不包含在本报告，不随公开源码发布。训练数组只来源于既有官方训练副本；无外部数据/权重，无测试标签、官方回执奖励、标签反推。现有开发划分重复使用，迁移后仍不是新holdout。

冻结源码与worker关键hash：

| 文件 | 实际SHA256 |
| --- | --- |
| snapshots/5ec9cf900024c26c99a7/full19_decoder.py | `8a7395e0cec010c6e3eb524597a92841902313b9fcc1e384b4e403f7420d0b8e` |
| snapshots/5ec9cf900024c26c99a7/fit_metric_update.py | `2d24091e069c91e62310faba4f701a51359616fd1534948e36fcbe3b26bee8e7` |
| snapshots/db1491efe0fe60a55e2c/attention_equilibrium_pc.py | `5895272cf0741bacb96e38e0beddd52d41fa479b1ce82b829ab6d47526b00604` |
| snapshots/5d9e629736162f457558/paired_decoder.py | `e25b1c5544c88d55dd61154487b28de4a8ececc83e73962bede426eac0f887bf` |
| snapshots/5d9e629736162f457558/full19_decoder.py | `8a7395e0cec010c6e3eb524597a92841902313b9fcc1e384b4e403f7420d0b8e` |
| snapshots/5d9e629736162f457558/fit_metric_update.py | `2d24091e069c91e62310faba4f701a51359616fd1534948e36fcbe3b26bee8e7` |
| snapshots/22f7f1d621b295f31a2b/world_decoder.py | `47ba7e6f99278231ec8d7f302de4f4b6b4ccc8797839a6de8130466bb29ea0cf` |
| snapshots/22f7f1d621b295f31a2b/paired_decoder.py | `e25b1c5544c88d55dd61154487b28de4a8ececc83e73962bede426eac0f887bf` |
| snapshots/22f7f1d621b295f31a2b/full19_decoder.py | `8a7395e0cec010c6e3eb524597a92841902313b9fcc1e384b4e403f7420d0b8e` |
| snapshots/22f7f1d621b295f31a2b/fit_metric_update.py | `2d24091e069c91e62310faba4f701a51359616fd1534948e36fcbe3b26bee8e7` |
| worker_template.py | `b59f109a5a4bbf8d947f1f24ed8f9ced4b77912bb5bf897802e7783ef14faa51` |
| line_parent_audit/full19/cache/source/runtime.py | `b73234f516e92f505102df01f23b205aada2a07b8195a2d4832d6c5f49ae59c9` |

已逐一核对job声明的冻结source_files，当前hash不匹配数：0。私有warm/full19/world绑定引用路径存在性已核对；大权重未在这次有界审计中全量重新hash，传输时必须按manifest逐一验证。

本地已有full19 fresh-process cold-load报告显示三个CPU smoke arm逐位一致，max_abs0，使用1e-10门槛。这不是Linux/CUDA已验证；model.pt构造函数仍依赖外部canonical baseline与teacher世界及绝对路径。初始函数迁移1e-3门槛属于另一项检查，不能被用作放宽GPU等价性。

所需Python库从当前源码读出：NumPy、pandas、PyTorch、SciPy、scikit-learn、CatBoost、joblib、threadpoolctl；复现时记录当前/目标版本和CUDA/GPU信息，先在隔离环境验证cold-load。controller/资源监测另依赖psutil。此审计没有在本机安装或修改环境。

必须先测相同recipe下吞吐和数值协议，再决定是否增加有机制依据的模型规模。more compute本身不能弥补训练关系未泛化、teacher分布差异、开发折选择偏差或研究策略缺口。官方比赛上传仍由用户操作。

当前D:/python发行包元数据版本（未加载模型）：numpy=2.4.2, pandas=3.0.2, torch=2.11.0+cpu, scipy=1.17.1, scikit-learn=1.8.0, catboost=1.2.10, joblib=1.5.3, threadpoolctl=3.6.0, psutil=7.2.2。
