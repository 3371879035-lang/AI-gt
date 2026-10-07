import base64, zipfile, io, os, hashlib, pandas as pd
R=r'D:\AI+钢铁\work\gpt_repo\work'
OUT=r'D:\AI+钢铁\work\gpt_extend'
os.makedirs(OUT,exist_ok=True)
def unpack(b64path, outcsv, tag):
    raw=base64.b64decode(open(b64path,'rb').read())
    z=zipfile.ZipFile(io.BytesIO(raw))
    names=z.namelist()
    df=pd.read_csv(z.open(names[0]))
    df.to_csv(outcsv,index=False)
    print('%-8s 包内=%s -> %s  %d行  iron=[%.1f,%.1f] time=[%.1f,%.1f]'%(tag,names,os.path.basename(outcsv),len(df),df.pred_tap_iron.min(),df.pred_tap_iron.max(),df.pred_tap_time_len.min(),df.pred_tap_time_len.max()))
    return df
v2=unpack(R+r'\dreamrsi_round2_v2_20260922_96.3589\submission.zip.b64', OUT+r'\v2_96.3589.csv','V2')
v3=unpack(R+r'\dreamrsi_round2_v3_20260923_candidate\submission.zip.b64', OUT+r'\v3_96.3723.csv','V3')
import numpy as np
print()
print('V2 vs V3: iron 是否完全相同 =',np.allclose(v2.pred_tap_iron,v3.pred_tap_iron),' (最大差 %.3g)'%np.abs(v2.pred_tap_iron-v3.pred_tap_iron).max())
print('          time 平均|差| = %.4f, 相关=%.6f'%(np.abs(v2.pred_tap_time_len-v3.pred_tap_time_len).mean(),np.corrcoef(v2.pred_tap_time_len,v3.pred_tap_time_len)[0,1]))
# 与我们的预测对比
ours=pd.read_csv(r'D:\AI+钢铁\复赛_test\result.csv')
print()
print('=== 我们(28模型堆叠) vs GPT V3 ===')
for c in ['pred_tap_iron','pred_tap_time_len']:
    d=ours[c]-v3[c]
    print('  %-18s 平均差 %+.2f 相关 %.6f'%(c,d.mean(),np.corrcoef(ours[c],v3[c])[0,1]))
