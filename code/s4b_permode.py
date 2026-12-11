"""Stage 4b: per-model national skill with a corrected cell mask."""
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

OUT = C.OUT
D = C.D
pat = re.compile(r'mrro_Lmon_(?P<model>.+?)_historical_(?P<variant>r\d+i\d+p\d+(?:f\d+)?)(?:_(?:gn|gr|gk))?_\d{6}-\d{6}\.nc$')

with xr.open_dataset(os.path.join(D, 'dataset', 'CNRDv1.0_mon_1961-2005.nc')) as ds:
    lat = ds.lat.values
coslat = np.cos(np.deg2rad(lat))
W = np.repeat(coslat[:, None], 248, axis=1)

vo, _, _ = C.load_series('cnrd')
no = C.national_series(vo, coslat)
ao = C.deseason(no)
yo = C.annual_mean(no)
print('reference: CNRD national mean %.3f, anomaly sd %.3f, annual sd %.3f' % (
    np.nanmean(no), np.nanstd(ao), np.nanstd(yo)))


def model_series(v, w):
    """National cosine-weighted mean over cells complete in time."""
    S = v.reshape(v.shape[0], -1)
    m = np.isfinite(S).all(axis=0)
    if m.sum() == 0:
        return None, 0
    ww = w.ravel()[m]
    return (S[:, m] * ww).sum(axis=1) / ww.sum(), int(m.sum())


rows = []
for sub in ['cmip5mrro0', 'cmip6mrro0']:
    gen = 'CMIP5' if sub.startswith('cmip5') else 'CMIP6'
    for f in sorted(glob.glob(os.path.join(D, sub, '*.nc'))):
        mm = pat.match(os.path.basename(f))
        if not mm:
            print('unparsed', os.path.basename(f))
            continue
        with xr.open_dataset(f) as ds:
            v = ds.mrro.values[:540].astype('float64')
        s, ncell = model_series(v, W)
        if s is None:
            rows.append({'gen': gen, 'model': mm.group('model'), 'variant': mm.group('variant'),
                         'ncell': 0, 'r_raw': np.nan, 'r_anom': np.nan,
                         'r_annual': np.nan, 'sd_anom_ratio': np.nan})
            continue
        a = C.deseason(s)
        y = C.annual_mean(s)
        rows.append({'gen': gen, 'model': mm.group('model'), 'variant': mm.group('variant'),
                     'ncell': ncell, 'r_raw': C.pearson(s, no), 'r_anom': C.pearson(a, ao),
                     'r_annual': C.pearson(y, yo),
                     'sd_anom_ratio': float(np.nanstd(a) / np.nanstd(ao))})

pm = pd.DataFrame(rows)
pm['ok'] = pm.ncell > 5000
pm.to_csv(os.path.join(OUT, 'per_model_national.csv'), index=False)
print(pm.to_string(index=False))

print('\n== summary (models with >5000 complete cells) ==')
for gen in ['CMIP5', 'CMIP6']:
    g = pm[(pm.gen == gen) & pm.ok]
    print('%s n=%d of %d' % (gen, len(g), (pm.gen == gen).sum()))
    print('  r_raw    mean %.3f  median %.3f' % (g.r_raw.mean(), g.r_raw.median()))
    print('  r_anom   mean %.3f  median %.3f  max %.3f  min %.3f' % (
        g.r_anom.mean(), g.r_anom.median(), g.r_anom.max(), g.r_anom.min()))
    print('  r_annual mean %.3f  median %.3f' % (g.r_annual.mean(), g.r_annual.median()))
    print('  anomaly sd ratio mean %.2f' % g.sd_anom_ratio.mean())
    print('  models with r_anom > 0.2: %d ; > 0.0: %d' % ((g.r_anom > 0.2).sum(), (g.r_anom > 0).sum()))

print('\nexcluded (incomplete coverage):')
print(pm[~pm.ok][['gen', 'model', 'ncell']].to_string(index=False))
