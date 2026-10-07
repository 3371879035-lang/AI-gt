import sys,joblib
sys.path.insert(0,r'''D:\AI+钢铁5\复赛提交文档\AIC-2026-53177580-求放过-AI+钢铁-张一涵\AIC-2026-53177580-代码工程\iron_pipeline''')
p=r'''D:\AI+钢铁5\复赛提交文档\AIC-2026-53177580-求放过-AI+钢铁-张一涵\AIC-2026-53177580-模型文件\iron\pipeline.joblib'''
try:
 m=joblib.load(p);print(type(m).__name__)
except Exception as e:print(type(e).__name__,str(e))
