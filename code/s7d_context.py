"""Stage 7d: context for the seasonal decomposition.

1. National mean annual runoff and the multiplicative bias ratio, to check
   whether the annual-cycle amplitude ratio simply reflects a mean bias.
2. Annual-anomaly correlation after removing the linear trend, to test whether
   the residual annual skill is only the forced trend.
3. Critical correlation values for the sample sizes used.
"""
import json
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT, load_series, national_series, pearson  # noqa: E402

NY = 45


def detrend(y):
    x = np.arange(y.size, dtype=float)
    b, a = np.polyfit(x, y, 1)
    return y - (a + b * x)


def main():
    obs, lon, lat = load_series('cnrd', '1961-2005')
    c5, _, _ = load_series('cmip5', '1961-2005')
    c6, _, _ = load_series('cmip6', '1961-2005')
    coslat = np.cos(np.deg2rad(lat))

    def ann(s):
        return s[: NY * 12].reshape(NY, 12).mean(1)

    o, m5, m6 = national_series(obs, coslat), national_series(c5, coslat), national_series(c6, coslat)
    ao, a5, a6 = ann(o), ann(m5), ann(m6)

    res = {}
    print('--- national mean annual runoff (mm/yr) ---')
    for name, a in (('CNRD', ao), ('CMIP5', a5), ('CMIP6', a6)):
        print(f'  {name}: {a.mean():.1f}')
        res[name] = float(a.mean())
    print(f'  bias ratio CMIP5/CNRD = {a5.mean()/ao.mean():.3f}')
    print(f'  bias ratio CMIP6/CNRD = {a6.mean()/ao.mean():.3f}')
    res['bias5'] = float(a5.mean() / ao.mean())
    res['bias6'] = float(a6.mean() / ao.mean())

    print('\n--- annual anomaly correlation, raw vs detrended (n=45) ---')
    for name, a in (('CMIP5', a5), ('CMIP6', a6)):
        an, on = a - a.mean(), ao - ao.mean()
        r_raw = pearson(an, on)
        r_det = pearson(detrend(an), detrend(on))
        res[f'r_annual_raw_{name}'] = r_raw
        res[f'r_annual_detrend_{name}'] = r_det
        print(f'  {name}: raw={r_raw:+.4f}  detrended={r_det:+.4f}')

    print('\n--- critical |r| at p=0.05 (two-sided) ---')
    for n in (12, 45, 176):
        df = n - 2
        tcrit = stats.t.ppf(0.975, df)
        rcrit = tcrit / np.sqrt(df + tcrit ** 2)
        res[f'rcrit_n{n}'] = float(rcrit)
        print(f'  n={n:4d}: |r| > {rcrit:.4f}')

    json.dump(res, open(os.path.join(OUT, 'stage7d_context.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
