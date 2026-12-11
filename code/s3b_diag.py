"""Diagnostics for the deseasonalised result."""
import os
import sys

import numpy as np
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

OUT = C.OUT
rid2 = np.load(os.path.join(OUT, 'rid_WRR2.npy'))
codes2 = open(os.path.join(OUT, 'codes_WRR2.txt')).read().split()
with xr.open_dataset(os.path.join(C.D, 'dataset', 'CNRDv1.0_mon_1961-2005.nc')) as ds:
    lat = ds.lat.values
coslat = np.cos(np.deg2rad(lat))

vo, _, _ = C.load_series('cnrd')
v5, _, _ = C.load_series('cmip5')
v6, _, _ = C.load_series('cmip6')


def nat(v):
    return C.national_series(v, coslat)


no, n5, n6 = nat(vo), nat(v5), nat(v6)
print('== national mean series ==')
print('raw r: cmip5 %.3f  cmip6 %.3f' % (C.pearson(n5, no), C.pearson(n6, no)))
print('std raw: obs %.2f cmip5 %.2f cmip6 %.2f' % (np.nanstd(no), np.nanstd(n5), np.nanstd(n6)))

ao, a5, a6 = C.deseason(no), C.deseason(n5), C.deseason(n6)
print('anomaly r: cmip5 %.3f  cmip6 %.3f' % (C.pearson(a5, ao), C.pearson(a6, ao)))
print('anomaly r between cmip5 and cmip6: %.3f' % C.pearson(a5, a6))
print('std anomaly: obs %.2f cmip5 %.2f cmip6 %.2f' % (np.nanstd(ao), np.nanstd(a5), np.nanstd(a6)))

yo, y5, y6 = C.annual_mean(no), C.annual_mean(n5), C.annual_mean(n6)
print('annual r: cmip5 %.3f  cmip6 %.3f' % (C.pearson(y5, yo), C.pearson(y6, yo)))
print('annual r cmip5 vs cmip6: %.3f' % C.pearson(y5, y6))
print('annual std: obs %.2f cmip5 %.2f cmip6 %.2f' % (np.nanstd(yo), np.nanstd(y5), np.nanstd(y6)))

print('\n== per-cell check on one wet region (F03) ==')
i = codes2.index('F03') + 1
m = rid2 == i
print('cells', int(m.sum()))
# regional mean series then anomaly
for nm, v in [('obs', vo), ('cmip5', v5), ('cmip6', v6)]:
    s = np.nanmean(v[:, m], axis=1)
    print('  %-6s raw std %.3f  anomaly std %.3f  ac1(anom) %.2f' % (
        nm, np.nanstd(s), np.nanstd(C.deseason(s)),
        np.corrcoef(C.deseason(s)[:-1], C.deseason(s)[1:])[0, 1]))

print('\n== per-cell anomaly r distribution (cmip5) ==')


def deseason_field(v):
    ny = v.shape[0] // 12
    a = v[: ny * 12].reshape(ny, 12, v.shape[1], v.shape[2])
    return (a - np.nanmean(a, axis=0, keepdims=True)).reshape(ny * 12, v.shape[1], v.shape[2])


for nm, v in [('cmip5', v5), ('cmip6', v6)]:
    S = deseason_field(v).reshape(540, -1)
    O = deseason_field(vo).reshape(540, -1)
    mm = np.isfinite(S).all(0) & np.isfinite(O).all(0)
    a, b = S[:, mm], O[:, mm]
    a = a - a.mean(0)
    b = b - b.mean(0)
    den = np.sqrt((a * a).sum(0) * (b * b).sum(0))
    r = (a * b).sum(0) / np.where(den > 0, den, np.nan)
    print('  %s  mean %.3f  median %.3f  p5 %.3f  p95 %.3f  frac>0.3 %.3f' % (
        nm, np.nanmean(r), np.nanmedian(r), np.nanpercentile(r, 5), np.nanpercentile(r, 95),
        np.nanmean(r > 0.3)))
