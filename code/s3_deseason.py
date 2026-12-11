"""Stage 3: deseasonalised anomaly evaluation (R1-8)."""
import json
import os
import sys

import numpy as np
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

OUT = C.OUT
rid2 = np.load(os.path.join(OUT, 'rid_WRR2.npy'))
rid1 = np.load(os.path.join(OUT, 'rid_WRR1.npy'))
codes2 = open(os.path.join(OUT, 'codes_WRR2.txt')).read().split()
codes1 = open(os.path.join(OUT, 'codes_WRR1.txt')).read().split()
tab = __import__('pandas').read_csv(os.path.join(OUT, 'regional_metrics_full.csv'))

with xr.open_dataset(os.path.join(C.D, 'dataset', 'CNRDv1.0_mon_1961-2005.nc')) as ds:
    lat = ds.lat.values
W = np.repeat(np.cos(np.deg2rad(lat))[:, None], rid2.shape[1], axis=1)


def deseason_field(v):
    nt = v.shape[0]
    ny = nt // 12
    a = v[: ny * 12].reshape(ny, 12, v.shape[1], v.shape[2])
    return (a - np.nanmean(a, axis=0, keepdims=True)).reshape(ny * 12, v.shape[1], v.shape[2])


def cell_r(s, o):
    """Per-cell Pearson r for (time, lat, lon) fields."""
    S = s.reshape(s.shape[0], -1)
    O = o.reshape(o.shape[0], -1)
    m = np.isfinite(S).all(0) & np.isfinite(O).all(0)
    out = np.full(S.shape[1], np.nan)
    if m.sum() == 0:
        return out.reshape(s.shape[1:])
    a, b = S[:, m], O[:, m]
    a = a - a.mean(0)
    b = b - b.mean(0)
    den = np.sqrt((a * a).sum(0) * (b * b).sum(0))
    out[m] = np.where(den > 0, (a * b).sum(0) / den, np.nan)
    return out.reshape(s.shape[1:])


def cell_d1(s, o):
    S = s.reshape(s.shape[0], -1)
    O = o.reshape(o.shape[0], -1)
    m = np.isfinite(S).all(0) & np.isfinite(O).all(0)
    out = np.full(S.shape[1], np.nan)
    if m.sum() == 0:
        return out.reshape(s.shape[1:])
    a, b = S[:, m], O[:, m]
    om = b.mean(0)
    den = np.abs(a - om).sum(0) + np.abs(b - om).sum(0)
    num = np.abs(a - b).sum(0)
    out[m] = np.where(den > 0, 1.0 - num / den, np.nan)
    return out.reshape(s.shape[1:])


def agg(field, rid, codes):
    out = {}
    for i, c in enumerate(codes):
        m = (rid == i + 1) & np.isfinite(field)
        out[c] = float((field[m] * W[m]).sum() / W[m].sum()) if m.sum() else np.nan
    return out


vo, _, _ = C.load_series('cnrd')
v5, _, _ = C.load_series('cmip5')
v6, _, _ = C.load_series('cmip6')

res = {}
for gen, v in [('cmip5', v5), ('cmip6', v6)]:
    an_s = deseason_field(v)
    an_o = deseason_field(vo)
    r_an = cell_r(an_s, an_o)
    d1_an = cell_d1(an_s, an_o)
    yr_s = np.array([np.nanmean(an_s[y * 12:(y + 1) * 12], axis=0) for y in range(an_s.shape[0] // 12)])
    yr_o = np.array([np.nanmean(an_o[y * 12:(y + 1) * 12], axis=0) for y in range(an_o.shape[0] // 12)])
    r_yr = cell_r(yr_s, yr_o)
    nat_r = float((r_an[np.isfinite(r_an)] * W[np.isfinite(r_an)]).sum() / W[np.isfinite(r_an)].sum())
    nat_d1 = float((d1_an[np.isfinite(d1_an)] * W[np.isfinite(d1_an)]).sum() / W[np.isfinite(d1_an)].sum())
    nat_ry = float((r_yr[np.isfinite(r_yr)] * W[np.isfinite(r_yr)]).sum() / W[np.isfinite(r_yr)].sum())
    res[gen] = {'nat_r_anom': nat_r, 'nat_d1_anom': nat_d1, 'nat_r_annual': nat_ry,
                'reg_r_anom': agg(r_an, rid2, codes2), 'reg_d1_anom': agg(d1_an, rid2, codes2),
                'reg_r_annual': agg(r_yr, rid2, codes2),
                'prim_r_anom': agg(r_an, rid1, codes1)}
    print('=' * 60)
    print(gen, 'anomaly national r = %.3f  d1 = %.3f  annual r = %.3f' % (nat_r, nat_d1, nat_ry))
    print('  primary anomaly r:', {k: round(x, 2) for k, x in res[gen]['prim_r_anom'].items()})

a5 = res['cmip5']['reg_r_anom']
a6 = res['cmip6']['reg_r_anom']
d = np.array([a6[c] - a5[c] for c in codes2])
print('\n== secondary-region anomaly correlation ==')
print('CMIP6 higher in %d of 80 ; lower in %d' % ((d > 0).sum(), (d < 0).sum()))
print('median anomaly r: CMIP5 %.3f  CMIP6 %.3f' % (
    np.nanmedian([a5[c] for c in codes2]), np.nanmedian([a6[c] for c in codes2])))
print('\nkey regions (raw r -> anomaly r):')
for c in ['F01', 'F02', 'F03', 'J01', 'J02', 'J03', 'H01', 'E01', 'E02', 'E03', 'E04', 'D01', 'D02', 'J06']:
    row = tab[tab.code == c].iloc[0]
    print('  %s %-8s raw %.3f/%.3f -> anom %.3f/%.3f' % (
        c, row.name_cn, row.pearson_r_cmip5, row.pearson_r_cmip6, a5[c], a6[c]))

out = {'nat': {g: {k: v for k, v in res[g].items() if isinstance(v, float)} for g in res},
       'reg': {g: {k: res[g][k] for k in ['reg_r_anom', 'reg_d1_anom', 'reg_r_annual', 'prim_r_anom']}
               for g in res}}
with open(os.path.join(OUT, 'stage3_deseason.json'), 'w') as fh:
    json.dump(out, fh, indent=1)
print('\nwrote stage3_deseason.json')
