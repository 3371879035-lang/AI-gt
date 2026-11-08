"""Check arithmetic association and memory order in the recovered dictionary."""
import numpy as np
from curvature_arithmetic import ArithmeticCurvature


class LayoutCurvature(ArithmeticCurvature):
    def __init__(self, high_product='quadratic_first', high_order='C', low_order='C', **kwargs):
        super().__init__(**kwargs)
        self.high_product, self.high_order, self.low_order = high_product, high_order, low_order

    def raw(self, x):
        high, low = super().raw(x)
        if self.high_product == 'derivative_first':
            core, derivative = low[:, 1:13], low[:, 13:18]
            high = np.column_stack([derivative[:, j]*core[:, k]*core[:, l]
                                    for j in range(5) for k in range(12) for l in range(k, 12)])
        return np.array(high, order=self.high_order), np.array(low, order=self.low_order)


_context = None


def layout_trial(config):
    global _context
    from runtime import ROOT, X, Y, XT, CTX
    import joblib
    import pandas as pd
    if _context is None:
        m = joblib.load(ROOT.parent/'round17_retrained_cubic_stopping/model/model.joblib')
        prefix = m.base.predict(XT)[:, 0]*np.exp(.57*m.components(XT)[0])
        gold = pd.read_csv(ROOT/'reference_c17.csv').iloc[:, 1].to_numpy()
        p8 = m.base.base.base.r12.base.base.predict(X)
        _context = m, prefix, gold, p8
    m, prefix, gold, p8 = _context
    curve = LayoutCurvature(**config).fit(X, Y, CTX, m.base.base.iron, p8, m.time)
    prediction = prefix*np.exp(-3*curve.predict(XT)); delta = prediction-gold
    equal = sum(f'{a:.10f}' == f'{b:.10f}' for a, b in zip(prediction, gold))
    return dict(configuration=config, mean=float(np.abs(delta).mean()), maximum=float(np.abs(delta).max()),
                rms=float(np.sqrt(np.mean(delta*delta))), identical_iron_values=int(equal)), curve
