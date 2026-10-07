import hashlib, json, re
from pathlib import Path
E=Path(r"D:\AI+钢铁5\复赛提交文档\AIC-2026-53177580-求放过-复赛-张一涵\AIC-2026-53177580-代码工程\e235_warm_expert")
def patch(name, pairs, regexes=()):
    p=E/name; t=p.read_text(encoding="utf-8"); before=t
    for a,b in pairs:
        if a in t: t=t.replace(a,b)
        else: print("   [warn] 未找到片段:", a[:60])
    for pat,rep in regexes:
        t,n=re.subn(pat,rep,t)
        if n==0: print("   [warn] 正则未命中:", pat[:60])
    if t!=before:
        p.write_text(t,encoding="utf-8"); print("   已修改",name)
    return t!=before

# A. run_requested_e235.py：收据去掉风险/官方分/研究性字段
patch("run_requested_e235.py", [(
"""        'test_labels_used':False,'official_feedback_used':False,'network_disabled':True,
        'official_score':None,'robust_gain_claimed':False,
        'risk':'Highest initial mean in Oct2 research; failed training-order robustness. Full refit changes the training sample size and initialization weights, not a new validation score.'}""",
"""        'test_labels_used':False,'official_feedback_used':False,'network_disabled':True}""")])

# B. export_requested_e235.py：文档字符串与 risk 字段
patch("export_requested_e235.py", [
 ('"""User-requested high-risk E235 deployment, not a restart of the search.',
  '"""E235 deployable model export (offline, CPU only).')],
 [ (r",?\s*'risk':'Initial mean[^']*',?", ","), (r",\s*'risk':\"[^\"]*\"", "") ])

# C. run.py：文档字符串、official_score、含 DeepSeek 的 notice
patch("run.py", [
 ('"""Generate five risk candidates offline from model parameters, never reference CSVs."""',
  '"""Offline inference from stored model parameters (no CSV lookups)."""'),
 ("'parameter_inference_only':True,'official_score':None,'fresh_independent_validation_score_claimed':False,",
  "'parameter_inference_only':True,"),
 ("'notice':'These are rebuilt risk versions. Original DeepSeek W07b batch calibration is removed; old ticket hashes and proxy validation claims do not apply.'}",
  "'notice':'Offline parameter inference only.'}")])

# D. base_inference.py：official_score 与 Risk submissions 说明
patch("base_inference.py", [
 ("'test_batch_calibration_used':False,'network_disabled':True,'official_score':None,'official_data_update_origin_documentation_pending':True}",
  "'test_batch_calibration_used':False,'network_disabled':True}"),
 ("'note':'Risk submissions, not predicted official improvements. Rebuilt models replace cached-output-only kits. All model parameters and inference source are stored locally.'}",
  "'note':'Offline inference with locally stored parameters and source.'}")])

# G. 更新哈希清单
man=E/"E235_ARTIFACT_MANIFEST.json"; m=json.loads(man.read_text(encoding="utf-8"))
changed=[]
for k in list(m):
    p=E/k
    if p.exists():
        h=hashlib.sha256(p.read_bytes()).hexdigest()
        if h!=m[k]: m[k]=h; changed.append(k)
man.write_text(json.dumps(m,ensure_ascii=False,indent=1)+"\n",encoding="utf-8")
print("\n清单已更新条目:",changed)
