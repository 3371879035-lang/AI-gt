# -*- coding: utf-8 -*-
"""判定: 标签到底是"公式+噪声"还是"强随机"
   实验1 确定性检验(近邻对) 实验2 单指标模型 实验3 符号回归"""
import numpy as np, pandas as pd, warnings, time
warnings.filterwarnings('ignore')
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors
import lightgbm as lgb
TR=r'D:\AI+钢铁\复赛_train'
d=pd.read_csv(TR+r'\train_samples.csv').merge(pd.read_csv(TR+r'\train_features.csv'),on='sample_id')
C=[c for c in d.columns if c not in ('sample_id','tap_iron','tap_time_len')]
X=d[C].values.astype(float); yI=d.tap_iron.values.astype(float); yT=d.tap_time_len.values.astype(float); n=len(X)
Xs=StandardScaler().fit_transform(X)
print('='*80); print('实验1: 确定性检验 —— 如果标签=F(X), 那特征越近标签应越接近')
print('='*80)
nn=NearestNeighbors(n_neighbors=6).fit(Xs)
dist,idx=nn.kneighbors(Xs)
# 排除自身
dist=dist[:,1:]; idx=idx[:,1:]
for label,y in [('iron',yI),('time',yT)]:
    print('  %s:'%label)
    for nn_ in [0,1,2]:
        dd=dist[:,nn_]; dlab=np.abs(y[idx[:,nn_]]-y)
        # 随机对基准
        r=np.random.RandomState(0).choice(n,20000); 
        base=np.abs(y[r]-y[np.random.RandomState(1).choice(n,20000)]).mean()
        # 只取最近的若干对
        k=np.argsort(dd)[:300]
        print('    第%d近邻: 距离中位 %.2f  标签差均值 %.1f  (随机对基准 %.1f)  比值 %.3f'%(nn_+1,np.median(dd[k]),dlab[k].mean(),base,dlab[k].mean()/base))
    print()
print('='*80); print('实验2: 单指标模型 (标签 = g(线性组合)) —— 用1维瓶颈神经网络逼近')
print('='*80)
import torch, torch.nn as nn
torch.set_num_threads(8)
def single_index(yv,seed=0,epochs=600):
    torch.manual_seed(seed)
    A=torch.tensor(Xs,dtype=torch.float32); Y=torch.tensor((yv-yv.mean())/yv.std(),dtype=torch.float32).view(-1,1)
    class Net(nn.Module):
        def __init__(s):
            super().__init__(); s.w=nn.Linear(A.shape[1],1); s.g=nn.Sequential(nn.Linear(1,32),nn.Tanh(),nn.Linear(32,32),nn.Tanh(),nn.Linear(32,1))
        def forward(s,x): return s.g(s.w(x))
    kf=KFold(5,shuffle=True,random_state=0); oof=np.zeros(n)
    for tr,va in kf.split(Xs):
        net=Net(); opt=torch.optim.Adam(net.parameters(),lr=5e-3); lf=nn.MSELoss()
        for ep in range(epochs):
            opt.zero_grad(); l=lf(net(A[tr]),Y[tr]); l.backward(); opt.step()
        with torch.no_grad(): oof[va]=net(A[va]).view(-1).numpy()*yv.std()+yv.mean()
    from sklearn.metrics import r2_score
    return r2_score(yv,oof)
for label,y in [('iron',yI),('time',yT)]:
    r2=single_index(y)
    print('  %s: 单指标模型 CV R2 = %.4f  (对比: GBM约0.94, poly2 0.906)'%(label,r2))
print()
print('='*80); print('实验3: 符号回归 (gplearn) 直接搜公式')
print('='*80)
try:
    from gplearn.genetic import SymbolicRegressor
    HAVE=True
except Exception as ex:
    HAVE=False; print('  gplearn 未安装:',ex)
if not HAVE:
    import subprocess,sys
    print('  正在安装 gplearn ...')
    subprocess.run([sys.executable,'-m','pip','install','-q','gplearn'],check=False)
    try:
        from gplearn.genetic import SymbolicRegressor; HAVE=True
    except Exception as ex: print('  安装失败',ex)
if HAVE:
    from gplearn.functions import make_function
    sub=600
    rs=np.random.RandomState(0); ii=rs.choice(n,sub,replace=False)
    t0=time.time()
    sg=SymbolicRegressor(population_size=3000,generations=25,stopping_criteria=1e-6,
                         function_set=('add','sub','mul','div','sqrt','log','abs','inv','max','min'),
                         parsimony_coefficient=0.0005,const_range=(-10,10),p_crossover=0.7,p_subtree_mutation=0.1,
                         p_hoist_mutation=0.05,p_point_mutation=0.1,max_samples=0.9,verbose=1,n_jobs=8,random_state=0)
    sg.fit(Xs[ii],yI[ii])
    print('  最优公式:',sg._program)
    print('  训练R2=%.4f  用时%.0fs'%(sg.score(Xs[ii],yI[ii]),time.time()-t0))
