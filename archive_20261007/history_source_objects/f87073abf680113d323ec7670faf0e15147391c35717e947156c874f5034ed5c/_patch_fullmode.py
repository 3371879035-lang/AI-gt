from pathlib import Path
N=Path(r"D:\AI+钢铁5\复赛提交文档\AIC-2026-53177580-求放过-复赛-张一涵")
E=N/"AIC-2026-53177580-代码工程"
# ---------- 1) reproduce_end_to_end.py: 新增 --mode full（含 E235 重训 + 铁冷训练） ----------
p=E/"reproduce_end_to_end.py"; t=p.read_text(encoding="utf-8")
t=t.replace('ap.add_argument("--mode", choices=["frozen", "retrain"], default="frozen")',
            'ap.add_argument("--mode", choices=["frozen", "retrain", "full"], default="frozen",\n'
            '                    help="frozen=随包冻结件；retrain=重训 181 专家；full=铁模型+181专家+E235 全部从零重训")')
old1='''    # ---- 1) E235 链路（铁次父代 + E235 时长列）----
    e235_out = a.work / "e235"
    if not (e235_out / "result.csv").exists():
        run([sys.executable, "-X", "utf8", "-B", str(E235 / "run_requested_e235.py"),
             "--kit", str(E235), "--data", str(a.data_dir), "--out", str(e235_out)])'''
new1='''    # ---- 1) E235 链路（铁次父代 + E235 时长列）----
    e235_out = a.work / "e235"
    e235_kit = E235
    if a.mode == "full":
        # 完整从零：先把训练子包复制到工作目录（保持材料只读），再现场重训 E235 暖专家
        train_copy = a.work / "e235_train"
        if not train_copy.exists():
            import shutil; shutil.copytree(HERE / "e235_warm_expert_train", train_copy)
        trained_kit = train_copy / "research" / "user_requested_E235" / "MODEL_REPRODUCTION"
        if not (trained_kit / "e235_model.joblib").exists():
            run([sys.executable, "-X", "utf8", "-B",
                 str(train_copy / "research" / "export_requested_e235.py"), "train",
                 "--data-dir", str(a.data_dir)])
        e235_kit = trained_kit
    if not (e235_out / "result.csv").exists():
        run([sys.executable, "-X", "utf8", "-B", str(e235_kit / "run_requested_e235.py"),
             "--kit", str(e235_kit), "--data", str(a.data_dir), "--out", str(e235_out)])'''
assert old1 in t; t=t.replace(old1,new1)
t=t.replace('    if a.mode == "retrain":','    if a.mode in ("retrain", "full"):')
# full 模式：铁列也来自冷训练
old2='''    print("[1] E235 链路   iron max|Δ|=%.3g   E235时间列 max|Δ|=%.3g" % (np.abs(iron - iron_ref).max(), np.abs(e235_t - e235_ref).max()))'''
new2='''    if a.mode == "full":
        # 铁模型从官方训练数据冷训练 + 冷推理（替代父代铁列）
        cold = a.work / "cold_model"; cold_out = a.work / "cold_iron"
        if not (cold_out / "result.csv").exists():
            run([sys.executable, str(HERE / "iron_pipeline" / "run.py"), "train",
                 "--data-dir", str(a.data_dir), "--model-dir", str(cold)])
            run([sys.executable, str(HERE / "iron_pipeline" / "run.py"), "predict",
                 "--data-dir", str(a.data_dir), "--model-dir", str(cold), "--out-dir", str(cold_out)])
        cold_rows = list(csv.reader((cold_out / "result.csv").open(encoding="utf-8-sig")))[1:]
        iron = np.array([float(r[1]) for r in cold_rows])
        print("[0] 铁冷训练     铁列 vs 父代铁列 max|Δ|=%.3g" % np.abs(iron - iron_ref).max())
    print("[1] E235 链路   iron max|Δ|=%.3g   E235时间列 max|Δ|=%.3g" % (np.abs(iron - iron_ref).max(), np.abs(e235_t - e235_ref).max()))'''
assert old2 in t; t=t.replace(old2,new2)
t=t.replace('print("[5] 与榜面提交逐字节一致: %s" % (sha == EXPECT))',
            'print("[5] 与榜面提交逐字节一致: %s" % (sha == EXPECT))\n'
            '    print("[6] 模式          %s%s" % (a.mode, "（铁模型 + 181 专家 + E235 暖专家均为现场重训）" if a.mode == "full" else ""))')
p.write_text(t,encoding="utf-8"); print("reproduce_end_to_end.py 已支持 --mode full")
# ---------- 2) verify_full_scratch.py: 可选第 4 参数 = 重训后的 E235 列 ----------
q=E/"validate/verify_full_scratch.py"; s=q.read_text(encoding="utf-8")
s=s.replace('''  python verify_full_scratch.py <作品根目录> <冷训练铁推理目录> <专家重训目录>
"""''','''  python verify_full_scratch.py <作品根目录> <冷训练铁推理目录> <专家重训目录> [重训后E235结果csv]
  第 4 个参数可选：给定时用【重训后的 E235 列】替代随包冻结列，得到真正的"全链从零"组装。
"""''')
s=s.replace('''e235 = np.array([float(r[2]) for r in list(csv.reader((TIME / "e235_time_package_result.csv").open(encoding="utf-8-sig")))[1:]])''',
'''frozen_e235 = np.array([float(r[2]) for r in list(csv.reader((TIME / "e235_time_package_result.csv").open(encoding="utf-8-sig")))[1:]])
if len(sys.argv) > 4 and Path(sys.argv[4]).exists():
    e235 = np.array([float(r[2]) for r in list(csv.reader(Path(sys.argv[4]).open(encoding="utf-8-sig")))[1:]])
    print("E235 列来源: 现场重训  (与冻结列 max|Δ|=%.3g)" % np.abs(e235 - frozen_e235).max())
else:
    e235 = frozen_e235
    print("E235 列来源: 随包冻结（未提供重训列）")''')
q.write_text(s,encoding="utf-8"); print("verify_full_scratch.py 已支持重训 E235 列")
