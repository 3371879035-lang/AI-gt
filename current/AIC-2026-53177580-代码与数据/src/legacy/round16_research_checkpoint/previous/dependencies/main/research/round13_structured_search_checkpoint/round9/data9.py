from env9 import ROOT, DATA, FEATURES, SEEDS, BASE
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold

def load_data(split='train'):
    return pd.read_csv(DATA / split / f'{split}_samples.csv').merge(
        pd.read_csv(DATA / split / f'{split}_features.csv'), on='sample_id', validate='one_to_one', sort=False)

def metrics(y, p):
    w = np.abs(np.asarray(y)-p).sum(axis=0)/np.asarray(y).sum(axis=0)
    return {'score': float(100-50*w.sum()), 'iron_wmape': float(w[0]), 'time_wmape': float(w[1]),
            'iron_mae_tonnes': float(np.abs(y-p).mean(axis=0)[0]),
            'time_mae_minutes': float(np.abs(y-p).mean(axis=0)[1])}

def fold_indices(n, seed, rows):
    return list(KFold(n_splits=n, shuffle=True, random_state=seed).split(np.arange(rows)))

