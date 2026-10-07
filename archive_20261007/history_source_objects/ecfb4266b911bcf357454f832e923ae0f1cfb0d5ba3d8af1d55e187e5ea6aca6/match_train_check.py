"""match_train_check: match our 2754 synthetic train rows to the real train taps (window features) and
validate the matching by label agreement (synthetic labels vs matched real labels)."""
import numpy as np, pandas as pd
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
th = pd.read_csv(G/'train'/'tap_history_train.csv', parse_dates=['reference_time']).sort_values('reference_time').reset_index(drop=True)
ours = pd.read_csv(OUR/'train_features.csv'); ots = pd.read_csv(OUR/'train_samples.csv')
y = ots.merge(ours, on='sample_id', validate='one_to_one')
Xo = y[HOURLY+BURD].to_numpy(float); so = y['spout_no'].to_numpy(int)
yo = y[['tap_iron','tap_time_len']].to_numpy(float)
yr = th[['tap_iron','tap_time_len']].to_numpy(float); sr = th['spout_no'].to_numpy(int); tr = th['reference_time']
print('synthetic', Xo.shape, 'real', len(th))
oh_idx = oh.set_index('clock')
def window_features(ts, w):
    F = np.zeros((len(ts), len(HOURLY)+len(BURD)))
    for i, t in enumerate(ts):
        m = (oh.clock > t - pd.Timedelta(hours=w)) & (oh.clock <= t)
        if m.sum() == 0: m = (oh.clock <= t) & (oh.clock > t - pd.Timedelta(hours=1))
        F[i, :len(HOURLY)] = oh.loc[m, HOURLY].mean().to_numpy(float)
        b = bc.cal_time <= t
        if b.sum() == 0: F[i, len(HOURLY):] = np.nan
        else:
            last = bc.loc[b].iloc[-1]; mb = (bc.cal_time > t - pd.Timedelta(hours=w)) & (bc.cal_time <= t)
            F[i, len(HOURLY):] = bc.loc[mb, BURD].mean().to_numpy(float) if mb.sum() else last[BURD].to_numpy(float)
    return F
for w in (1,3,6):
    Xr = window_features(tr, w)
    A = np.vstack([Xo, Xr]); mu = np.nanmean(A,0); sd = np.nanstd(A,0)+1e-9
    Ao = (Xo-mu)/sd; Ar = (Xr-mu)/sd
    Ao = np.nan_to_num(Ao); Ar = np.nan_to_num(Ar)
    D = ((Ao[:,None,:]-Ar[None,:,:])**2).sum(2) + 3.0*(so[:,None] != sr[None,:])
    r, c = linear_sum_assignment(D)
    lab_mae = np.abs(yo[r]-yr[c]).mean(0)
    lab_corr = [np.corrcoef(yo[r][:,k], yr[c][:,k])[0,1] for k in (0,1)]
    rnd = np.random.default_rng(0).permutation(len(th))
    rlab = np.abs(yo-yr[rnd]).mean(0)
    print('w=%dh matched: dist %.4f | label MAE iron %.2f time %.2f | corr %.4f/%.4f || random-pair MAE iron %.2f time %.2f' % (
        w, D[r,c].mean(), lab_mae[0], lab_mae[1], lab_corr[0], lab_corr[1], rlab[0], rlab[1]))