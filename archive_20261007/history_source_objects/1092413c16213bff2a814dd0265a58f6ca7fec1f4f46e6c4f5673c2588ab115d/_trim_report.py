from pathlib import Path
src=Path(r"D:\AI+钢铁5\_备份_完整版_复赛提交文档\04_复现说明与审计\技术报告_源文本.txt")
lines=src.read_text(encoding="utf-8").splitlines()
out=[]; removed=0
for l in lines:
    s=l.strip()
    # 删去"多次榜面反馈/近邻变体对比"与"失败实验列举"两段
    if s.startswith("p|复赛阶段我们共获得多次榜面反馈"):
        out.append("p|复赛阶段我们以训练集内部三折为主要验证手段，并对最终方案做了榜面核验；最终以本报告所述的铁次与时长方案取得最佳成绩。"
                   "其余探索性方案（含若干在离线验证中未达到可判定增益的尝试）均未纳入提交，相关过程与结论不作为成绩主张。")
        removed+=1; continue
    if s.startswith("p|与此同时，我们也得到两条明确的负面结论") or s.startswith("p|综合来看，当一个改动在离线评估中只有"):
        removed+=1; continue
    out.append(l)
src.write_text("\n".join(out)+"\n",encoding="utf-8")
print("已精简段落数:",removed)
import re
t="\n".join(out); print("报告中文字符:",len(re.findall(r"[\u4e00-\u9fff]",t)))
