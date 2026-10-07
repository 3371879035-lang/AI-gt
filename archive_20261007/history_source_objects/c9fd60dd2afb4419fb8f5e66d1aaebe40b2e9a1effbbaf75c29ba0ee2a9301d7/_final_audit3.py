import zipfile, hashlib
from pathlib import Path
z=Path(r"D:\AI+钢铁5\AIC-2026-53177580-复赛作品材料.zip")
zf=zipfile.ZipFile(z)
bad=zf.testzip()
print("① ZIP 完整性(CRC 全量校验):", "全部通过" if bad is None else ("损坏条目 "+str(bad)))
print("   条目数:",len(zf.namelist()))
root=zf.namelist()[0].split("/")[0]
print("   内部根目录:",root)
need={
 "AIC-2026-53177580-README.md":"README",
 "AIC-2026-53177580-requirements.txt":"requirements",
 "AIC-2026-53177580-技术报告.docx":"技术报告(docx)",
 "AIC-2026-53177580-技术报告.pdf":"技术报告(pdf)",
 "AIC-2026-53177580-结果文档/求放过_bf_tap_predict_round2.zip":"结果zip(规范名)",
 "AIC-2026-53177580-结果文档/result.csv":"结果csv",
 "01_算法代码/time_pipeline/reproduce_result.py":"复现入口",
 "01_算法代码/iron_pipeline/run.py":"铁侧入口",
 "01_算法代码/validate/verify_cold_end_to_end.py":"冷路径校验",
 "01_算法代码/validate/validate_submission.py":"校验脚本",
 "02_模型文件/iron/pipeline.joblib":"铁模型",
 "02_模型文件/iron/TRAIN.json":"训练配置",
 "02_模型文件/time/experts_full_time.npz":"141专家",
 "03_数据/e235_iron.txt":"冻结铁列",
 "03_数据/sample_ids.json":"ID顺序",
 "04_复现说明与审计/REPRODUCE.md":"复现说明",
 "04_复现说明与审计/COMPLIANCE.md":"合规说明",
}
print("② 必备文件检查:")
for k,v in need.items():
    p=root+"/"+k
    ok = p in zf.namelist()
    print("   %-46s %s"%(v,"OK" if ok else "缺失!"))
pool=[n for n in zf.namelist() if "/poolT/t_" in n and n.endswith(".npy")]
print("③ poolT 专家文件数:",len(pool),"(应 40)")
# 文档中声明的关键哈希 vs 实际
exp={"03_数据/e235_iron.txt":"49b287688a3368c2ade7362e5c6d3ee3b4495a0bdd4276aa2b80bdec25b7ae45",
     "02_模型文件/iron/pipeline.joblib":None,
     "02_模型文件/time/experts_full_time.npz":"8330da7e900712216e55ebff9998d1360a0e8f49c41af7a1c053a5be9fe1524d"}
print("④ 文档声明哈希 vs 包内实际:")
for k,e in exp.items():
    h=hashlib.sha256(zf.read(root+"/"+k)).hexdigest()
    print("   %-40s %s%s"%(k,h[:32]," (=声明值 OK)" if e and h==e else (" (声明值 %s %s)"%(e[:16],"匹配" if e and h==e else "不匹配!")) if e else ""))
rz=zipfile.ZipFile(__import__("io").BytesIO(zf.read(root+"/AIC-2026-53177580-结果文档/求放过_bf_tap_predict_round2.zip")))
inner=rz.read("result.csv")
print("⑤ 结果 zip: 条目",rz.namelist(),"内层 sha256",hashlib.sha256(inner).hexdigest()[:32])
print("   与 结果文档/result.csv 相同:",inner==zf.read(root+"/AIC-2026-53177580-结果文档/result.csv"))
# 陈旧哈希/措辞检查
stale=["53B3DE0F","192A21E6","D769868B","5B28E8A2","十秒","_repro_iron 目录","2608"]
print("⑥ 陈旧内容检查:")
for s in stale:
    hits=[]
    for n in zf.namelist():
        if n.endswith((".md",".txt")) and root+"/" in n:
            try:
                if s in zf.read(n).decode("utf-8","ignore"): hits.append(n.split("/")[-1])
            except Exception: pass
    print("   %-12s 出现在: %s"%(s,hits if hits else "无"))
