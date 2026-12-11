"""Stage 4: per-model anomaly skill, median ensemble, 2006-2014 extension."""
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

vo, _, _ = C.load_series('cnrd')
no = C.national_series(vo, coslat)
ao = C.deseason(no)
yo = C.annual_mean(no)

rows = []
for sub in ['cmip5mrro0', 'cmip6mrro0']:
    gen = 'CMIP5' if sub.startswith('cmip5') else 'CMIP6'
    for f in sorted(glob.glob(os.path.join(D, sub, '*.nc'))):
        m = pat.match(os.path.basename(f))
        if not m:
            continue
        with xr.open_dataset(f) as ds:
            v = ds.mrro.values[:540].astype('float64')
        s = C.national_series(v, coslat)
        a = C.deseason(s)
        y = C.annual_mean(s)
        rows.append({'gen': gen, 'model': m.group('model'), 'variant': m.group('variant'),
                     'r_raw': C.pearson(s, no), 'r_anom': C.pearson(a, ao), 'r_annual': C.pearson(y, yo),
                     'sd_anom_ratio': float(np.nanstd(a) / np.nanstd(ao))})
        print('%-6s %-20s %-10s raw %.3f anom %.3f annual %.3f sdratio %.2f' % (
            gen, m.group('model'), m.group('variant'),
            rows[-1]['r_raw'], rows[-1]['r_anom'], rows[-1]['r_annual'], rows[-1]['sd_anom_ratio']))

pm = pd.DataFrame(rows)
pm.to_csv(os.path.join(OUT, 'per_model_national.csv'), index=False)

print('\n== per-model national summary ==')
for gen in ['CMIP5', 'CMIP6']:
    g = pm[pm.gen == gen]
    print('%s n=%d  r_raw mean %.3f  r_anom mean %.3f median %.3f  max %.3f  r_annual mean %.3f  sd_ratio mean %.2f' % (
        gen, len(g), g.r_raw.mean(), g.r_anom.mean(), g.r_anom.median(), g.r_anom.max(),
        g.r_annual.mean(), g.sd_anom_ratio.mean()))
    print('   models with anomaly r > 0.3: %d ; > 0.2: %d ; > 0.0: %d' % (
        (g.r_anom > 0.3).sum(), (g.r_anom > 0.2).sum(), (g.r_anom > 0).sum()))
print('\nensemble-mean anomaly r for reference: CMIP5 0.080, CMIP6 0.024')

# ---- median ensemble over 1961-2005 ----
print('\n== mean vs median ensemble ==')
med = {}
for sub in ['cmip5mrro0', 'cmip6mrro0']:
    gen = 'cmip5' if sub.startswith('cmip5') else 'cmip6'
    files = sorted(glob.glob(os.path.join(D, sub, '*.nc')))
    arr = np.full((len(files), 540, 141, 248), np.nan, dtype='float32')
    for i, f in enumerate(files):
        with xr.open_dataset(f) as ds:
            arr[i] = ds.mrro.values[:540]
    med[gen] = np.nanmedian(arr, axis=0)
    del arr

import pandas as _pd
tab = _pd.read_csv(os.path.join(OUT, 'regional_metrics_full.csv'))
rid1 = np.load(os.path.join(OUT, 'rid_WRR1.npy'))
codes1 = open(os.path.join(OUT, 'codes_WRR1.txt')).read().split()
rid2 = np.load(os.path.join(OUT, 'rid_WRR2.npy'))
codes2 = open(os.path.join(OUT, 'codes_WRR2.txt')).read().split()
W = np.repeat(coslat[:, None], rid2.shape[1], axis=1)


def cell_r(s, o):
    S = s.reshape(s.shape[0], -1)
    O = o.reshape(o.shape[0], -1)
    m = np.isfinite(S).all(0) & np.isfinite(O).all(0)
    out = np.full(S.shape[1], np.nan)
    a, b = S[:, m], O[:, m]
    a = a - a.mean(0)
    b = b - b.mean(0)
    den = np.sqrt((a * a).sum(0) * (b * b).sum(0))
    out[m] = np.where(den > 0, (a * b).sum(0) / den, np.nan)
    return out.reshape(s.shape[1:])


def agg(f, rid, codes):
    return {c: float((f[(rid == i + 1) & np.isfinite(f)] * W[(rid == i + 1) & np.isfinite(f)]).sum() /
                     W[(rid == i + 1) & np.isfinite(f)].sum()) if ((rid == i + 1) & np.isfinite(f)).sum() else np.nan
            for i, c in enumerate(codes)}


mm = {}
for gen in ['cmip5', 'cmip6']:
    v = C.load_series(gen)[0]
    r_mean = cell_r(v, vo)
    r_med = cell_r(med[gen], vo)
    nat_mean = float((r_mean[np.isfinite(r_mean)] * W[np.isfinite(r_mean)]).sum() / W[np.isfinite(r_mean)].sum())
    nat_med = float((r_med[np.isfinite(r_med)] * W[np.isfinite(r_med)]).sum() / W[np.isfinite(r_med)].sum())
    a_mean = agg(r_mean, rid1, codes1)
    a_med = agg(r_med, rid1, codes1)
    mm[gen] = {'nat_mean': nat_mean, 'nat_median': nat_med,
               'prim_mean': a_mean, 'prim_median': a_med}
    print('%s national r: mean %.3f  median %.3f' % (gen, nat_mean, nat_med))
    print('   primary: ' + ', '.join('%s %.2f/%.2f' % (c, a_mean[c], a_med[c]) for c in codes1))

# ---- CMIP6 2006-2014 extension ----
print('\n== CMIP6 2006-2014 extension ==')
with xr.open_dataset(os.path.join(D, 'dataset', 'CNRDv1.0_mon_1961-2014.nc')) as ds:
    o14 = ds.qtot.values.astype('float64')
with xr.open_dataset(os.path.join(D, 'dataset', 'cmip6_mrro0_ensmean_1961-2014.nc')) as ds:
    m14 = ds.mrro.values.astype('float64')
print('shapes', o14.shape, m14.shape)
ext = {}
for lab, sl in [('1961-2005', slice(0, 540)), ('2006-2014', slice(540, 648))]:
    r = cell_r(m14[sl], o14[sl])
    nat = float((r[np.isfinite(r)] * W[np.isfinite(r)]).sum() / W[np.isfinite(r)].sum())
    a = agg(r, rid1, codes1)
    ext[lab] = {'nat': nat, 'prim': a}
    print('%s  national r = %.3f' % (lab, nat))
    print('   ' + ', '.join('%s %.2f' % (c, a[c]) for c in codes1))

res = {'per_model': pm.to_dict('records'), 'mean_median': mm, 'ext2014': ext}
with open(os.path.join(OUT, 'stage4.json'), 'w') as fh:
    json.dump(res, fh, indent=1)
print('\nwrote stage4.json')
