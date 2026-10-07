"""match_test: try to recover the Jan-2025 reference times of the 322 anonymised test rows by
matching their 21 features against windowed features computed from the real hourly/burden tables."""
import sys, numpy as np, pandas as pd
from pathlib import Path
from scipy.optimize import linear_sum_assignment
G = Path(r"Z:\research\git_steel\ai+钢铁炉次预测\data")
OUR = Path(r"X:\repro_repo\work\v20y_final_20260926\data")
HOURLY = ['air_volume','cold_air_press','hot_air_press','oxygen','hot_air_temp','coal_rate','humidity','gas_rate',
          'furnace_top_press','upper_press_diff','lower_press_diff','total_press_diff','air_press_ratio',
          'furnace_top_temp_avg','air_speed','furnace_throat_temp']
BURD = ['pig','all_quality','consumption','fuel_rate','coke_rate']
oh = pd.read_csv(G/'train'/'operation_hourly.csv', parse_dates=['clock']).sort_values('clock').reset_index(drop=True)
bc = pd.read_csv(G/'train'/'burden_change.csv', parse_dates=['cal_time']).sort_values('cal_time').reset_index(drop=True)
ta = pd.read_csv(G/'test'/'test_a_samples.csv', parse_dates=['reference_time'])
jan = ta[(ta.reference_time >= '2025-01-01') & (ta.reference_time < '2025-02-01')].reset_index(drop=True)
ours = pd.read_csv(OUR/'test_features.csv')
ot = pd.read_csv(r"X:\repro_repo\work\v20y_final_20260926\data\test_samples.csv")[['sample_id','spout_no']]
y = pd.concat([ot, ours.drop(columns=['sample_id'])], axis=1)
Xo = y[HOURLY+BURD].to_numpy(float); so = y['spout_no'].to_numpy(int)
print('ours', Xo.shape, 'jan taps', len(jan))
# pool scaling
def z(X, mu, sd): return (X-mu)/sd
def window_features(w_hours):
    feats = np.zeros((len(jan), len(HOURLY)+len(BURD)))
    for i, row in jan.iterrows():
        t = row.reference_time; t0 = t - pd.Timedelta(hours=w_hours)
        m = (oh.clock > t0) & (oh.clock <= t)
        if m.sum() == 0: m = (oh.clock <= t) & (oh.clock > t - pd.Timedelta(hours=1))
        feats[i, :len(HOURLY)] = oh.loc[m, HOURLY].mean().to_numpy(float)
        # burden: carry-forward last event before t, plus mean over window if any
        b = (bc.cal_time <= t)
        if b.sum() == 0: feats[i, len(HOURLY):] = np.nan
        else:
            last = bc.loc[b].iloc[-1]
            mb = (bc.cal_time > t0) & (bc.cal_time <= t)
            meanv = bc.loc[mb, BURD].mean().to_numpy(float) if mb.sum() else last[BURD].to_numpy(float)
            feats[i, len(HOURLY):] = meanv
    return feats
for w in (1,2,3,6,12,24,48):
    Xr = window_features(w)
    A = np.vstack([Xo, Xr])
    mu = A.mean(0); sd = A.std(0) + 1e-9
    Ao = z(Xo, mu, sd); Ar = z(Xr, mu, sd)
    # distance with spout_no penalty
    D = ((Ao[:,None,:]-Ar[None,:,:])**2).sum(2) + 3.0*(so[:,None] != jan['spout_no'].to_numpy()[None,:])
    r, c = linear_sum_assignment(D)
    matched = D[r, c].mean()
    rnd = D.mean()
    print('window %2dh: matched dist %.4f | random %.4f | ratio %.3f' % (w, matched, rnd, matched/rnd))