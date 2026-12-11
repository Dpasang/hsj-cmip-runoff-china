"""Stage 5: bootstrap CIs for regional differences; ESGF metadata extraction."""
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
rng = np.random.default_rng(20261211)

rid2 = np.load(os.path.join(OUT, 'rid_WRR2.npy'))
codes2 = open(os.path.join(OUT, 'codes_WRR2.txt')).read().split()
with xr.open_dataset(os.path.join(D, 'dataset', 'CNRDv1.0_mon_1961-2005.nc')) as ds:
    lat = ds.lat.values
W = np.repeat(np.cos(np.deg2rad(lat))[:, None], rid2.shape[1], axis=1)

vo, _, _ = C.load_series('cnrd')
v5, _, _ = C.load_series('cmip5')
v6, _, _ = C.load_series('cmip6')

O = vo.reshape(540, -1)
S5 = v5.reshape(540, -1)
S6 = v6.reshape(540, -1)
base = np.isfinite(O).all(0) & np.isfinite(S5).all(0) & np.isfinite(S6).all(0)
print('cells usable for bootstrap:', int(base.sum()))


Sb5 = np.ascontiguousarray(S5[:, base], dtype='float32')
Sb6 = np.ascontiguousarray(S6[:, base], dtype='float32')
Ob = np.ascontiguousarray(O[:, base], dtype='float32')
ncells = base.sum()


def cellr(Sb, idx):
    a = Sb[idx]
    b = Ob[idx]
    a = a - a.mean(0)
    b = b - b.mean(0)
    den = np.sqrt(np.einsum('ij,ij->j', a, a) * np.einsum('ij,ij->j', b, b))
    out = np.full(ncells, np.nan, dtype='float32')
    ok = den > 0
    out[ok] = np.einsum('ij,ij->j', a[:, ok], b[:, ok]) / den[ok]
    full = np.full(O.shape[1], np.nan, dtype='float32')
    full[base] = out
    return full.reshape(rid2.shape)


def agg(f, rid, codes):
    return np.array([(f[(rid == i + 1) & np.isfinite(f)] * W[(rid == i + 1) & np.isfinite(f)]).sum() /
                     W[(rid == i + 1) & np.isfinite(f)].sum() for i, c in enumerate(codes)])


years = np.arange(45)
idx0 = np.concatenate([np.arange(y * 12, y * 12 + 12) for y in years])
r5_0 = agg(cellr(Sb5, idx0), rid2, codes2)
r6_0 = agg(cellr(Sb6, idx0), rid2, codes2)
d0 = r6_0 - r5_0

NB = 200
boot = np.full((NB, len(codes2)), np.nan)
for k in range(NB):
    ys = rng.choice(years, size=45, replace=True)
    idx = np.concatenate([np.arange(y * 12, y * 12 + 12) for y in ys])
    boot[k] = agg(cellr(Sb6, idx), rid2, codes2) - agg(cellr(Sb5, idx), rid2, codes2)
    if (k + 1) % 25 == 0:
        print('  draw', k + 1, flush=True)

lo = np.nanpercentile(boot, 5, axis=0)
hi = np.nanpercentile(boot, 95, axis=0)
names = pd.read_csv(os.path.join(OUT, 'cells_per_region.csv'))
bt = pd.DataFrame({'code': codes2, 'name_cn': names.name_cn.values, 'ncell': names.ncell.values,
                   'r_cmip5': r5_0, 'r_cmip6': r6_0, 'diff': d0,
                   'ci90_lo': lo, 'ci90_hi': hi})
bt['excludes_zero'] = (bt.ci90_lo > 0) | (bt.ci90_hi < 0)
bt.to_csv(os.path.join(OUT, 'bootstrap_regional.csv'), index=False)

print('\n== bootstrap summary ==')
print('regions with 90%% CI excluding zero: %d of 80' % bt.excludes_zero.sum())
print('  of the %d regions with a positive difference, %d exclude zero' % (
    (d0 > 0).sum(), ((d0 > 0) & bt.excludes_zero).sum()))
print('\nsmallest-cell regions:')
print(bt.nsmallest(6, 'ncell')[['code', 'name_cn', 'ncell', 'diff', 'ci90_lo', 'ci90_hi', 'excludes_zero']].to_string(index=False))
print('\nlargest-cell regions:')
print(bt.nlargest(4, 'ncell')[['code', 'name_cn', 'ncell', 'diff', 'ci90_lo', 'ci90_hi']].to_string(index=False))
print('\nncell distribution: min %d  p25 %.0f  median %.0f  max %d' % (
    bt.ncell.min(), bt.ncell.quantile(.25), bt.ncell.median(), bt.ncell.max()))
print('regions with <10 cells: %d ; <20 cells: %d' % ((bt.ncell < 10).sum(), (bt.ncell < 20).sum()))
print('\nby macro-region (first letter) mean ncell:')
print(bt.groupby(bt.code.str[0]).ncell.agg(['count', 'min', 'median', 'max']).to_string())

# ---- ESGF metadata ----
print('\n== file metadata ==')
pat = re.compile(r'mrro_Lmon_(?P<model>.+?)_historical_(?P<variant>r\d+i\d+p\d+(?:f\d+)?)(?:_(?:gn|gr|gk))?_\d{6}-\d{6}\.nc$')
meta = []
for sub in ['cmip5mrro0', 'cmip6mrro0']:
    for f in sorted(glob.glob(os.path.join(D, sub, '*.nc'))):
        m = pat.match(os.path.basename(f))
        if not m:
            continue
        with xr.open_dataset(f) as ds:
            a = ds.attrs
            keep = {k: str(a.get(k, '')) for k in
                    ['model_id', 'source_id', 'variant_label', 'version', 'creation_date',
                     'tracking_id', 'institution_id', 'grid_label', 'nominal_resolution']}
        meta.append({'gen': 'CMIP5' if sub.startswith('cmip5') else 'CMIP6',
                     'model': m.group('model'), 'variant': m.group('variant'), **keep})
md = pd.DataFrame(meta)
md.to_csv(os.path.join(OUT, 'model_metadata.csv'), index=False)
print(md.head(3).to_string(index=False))
print('\nversion field non-empty:', (md.version != '').sum(), 'of', len(md))
print(md[md.version != ''][['model', 'version']].head(10).to_string(index=False))
print('\ncreation_date present:', (md.creation_date != '').sum())
