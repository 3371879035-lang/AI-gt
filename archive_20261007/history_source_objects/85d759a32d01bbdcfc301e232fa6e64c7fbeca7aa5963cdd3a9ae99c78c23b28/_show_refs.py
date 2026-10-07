from pathlib import Path
p=Path(r"D:\AI+钢铁5\复赛提交文档\04_复现说明与审计\COMPLIANCE.md")
for i,l in enumerate(p.read_text(encoding="utf-8").splitlines()):
    if "V20Y_OFFICIAL_SCORE" in l or "V20Y_DELIVERY_VERIFIED" in l or "V20Y_RELEASE_MANIFEST" in l:
        print(i,"|",l.strip())
