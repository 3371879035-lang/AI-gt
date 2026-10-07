import csv, io, zipfile, hashlib, json
from pathlib import Path
import numpy as np
T=Path(r'D:\AI+钢铁5\_clean_check')
def rows(txt): return list(csv.reader(io.StringIO(txt)))[1:]
rep=(T/'reproduced'/'result.csv').read_bytes()
ship=zipfile.ZipFile(T/'AIC-2026-53177580_结果文件_submission.zip').read('result.csv')
print("② 交付结果 vs 复现结果 逐字节:",rep==ship)
print("   交付结果 sha256:",hashlib.sha256(ship).hexdigest())
print("   交付 result.csv (顶层) 相同:",(T/'AIC-2026-53177580_结果文件_result.csv').read_bytes()==ship)
print("   提交 zip sha256:",hashlib.sha256((T/'AIC-2026-53177580_结果文件_submission.zip').read_bytes()).hexdigest())
# ③ 铁列重建 10 位小数差异行数
rb=rows((T/'_iron_rebuild'/'result.csv').read_text(encoding='utf-8-sig'))
e2=rows((T/'03_数据'/'e235_iron.txt').read_text(encoding='utf-8').splitlines() and (T/'03_数据'/'e235_iron.txt').read_text(encoding='utf-8'))
# e235_iron.txt 只有值没有表头
vals=[x for x in (T/'03_数据'/'e235_iron.txt').read_text(encoding='utf-8').split() if x.strip()]
sub=rows(rep.decode('utf-8-sig'))
diff=[(i,rb[i][1],vals[i],sub[i][1]) for i in range(322) if rb[i][1]!=vals[i]]
print("③ 铁列重建: 与冻结铁列文本不同的行数 =",len(diff))
for d in diff[:3]: print("   行%d 重建=%s 冻结=%s 提交=%s"%d)
print("   提交铁列 == 冻结铁列 逐行:",[r[1] for r in sub]==vals)
# ④ 格式校验
ids=json.loads((T/'03_数据'/'sample_ids.json').read_text(encoding='utf-8'))
ir=np.array([float(r[1]) for r in sub]); tv=np.array([float(r[2]) for r in sub])
print("④ 行数=%d id顺序=%s 有限=%s 正=%s 列数=%s"%(
  len(sub),[r[0] for r in sub]==[str(s) for s in ids],bool(np.isfinite(ir).all() and np.isfinite(tv).all()),
  bool((ir>0).all() and (tv>0).all()),len(sub[0])))
print("   小数位: iron 最大=%d time 最大=%d"%(
  max(len(r[1].split('.')[1]) if '.' in r[1] else 0 for r in sub),
  max(len(r[2].split('.')[1]) if '.' in r[2] else 0 for r in sub)))
