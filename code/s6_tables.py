"""Stage 6: rebuild every table the manuscript quotes, in the manuscript's own
convention (cosine-latitude-weighted mean of per-cell metrics), and resolve the
classification of the 80 secondary regions.

Inputs  : out/cellr_*.npy, celld1_*.npy, cellkge_*.npy, rid_WRR1.npy, rid_WRR2.npy,
          codes_WRR1.txt, codes_WRR2.txt, regional_metrics_full.csv
Outputs : out/tab_level1.csv, out/tab_counts.csv, out/tab_class80.csv
"""
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

OUT = C.OUT
rid1 = np.load(os.path.join(OUT, 'rid_WRR1.npy'))
rid2 = np.load(os.path.join(OUT, 'rid_WRR2.npy'))
codes1 = open(os.path.join(OUT, 'codes_WRR1.txt')).read().split()
codes2 = open(os.path.join(OUT, 'codes_WRR2.txt')).read().split()

with xr.open_dataset(os.path.join(C.D, 'dataset', 'CNRDv1.0_mon_1961-2005.nc')) as ds:
    lat = ds.lat.values
W = np.repeat(np.cos(np.deg2rad(lat))[:, None], rid1.shape[1], axis=1)

fields = {}
for gen in ('cmip5', 'cmip6'):
    fields[gen] = {
        'r': np.load(os.path.join(OUT, 'cellr_%s.npy' % gen)),
        'd1': np.load(os.path.join(OUT, 'celld1_%s.npy' % gen)),
        'kge': np.load(os.path.join(OUT, 'cellkge_%s.npy' % gen)),
    }


def wmean(field, rid, i):
    m = (rid == i + 1) & np.isfinite(field)
    if m.sum() == 0:
        return np.nan
    return float((field[m] * W[m]).sum() / W[m].sum())


def wmean_all(field):
    m = np.isfinite(field)
    return float((field[m] * W[m]).sum() / W[m].sum())


# ---------------------------------------------------------------- level 1
rows = []
for met in ('r', 'd1', 'kge'):
    v5, v6 = fields['cmip5'][met], fields['cmip6'][met]
    rows.append(dict(code='CN', name='China', metric=met,
                     cmip5=wmean_all(v5), cmip6=wmean_all(v6),
                     diff=wmean_all(v6) - wmean_all(v5)))
    for i, c in enumerate(codes1):
        a, b = wmean(v5, rid1, i), wmean(v6, rid1, i)
        rows.append(dict(code=c, name=c, metric=met, cmip5=a, cmip6=b, diff=b - a))
lv1 = pd.DataFrame(rows)
lv1.to_csv(os.path.join(OUT, 'tab_level1.csv'), index=False)

# ------------------------------------------------- level 2 / classifications
full = pd.read_csv(os.path.join(OUT, 'regional_metrics_full.csv'))
full['dr'] = full.pearson_r_cmip6 - full.pearson_r_cmip5
full['dd1'] = full.d1_cmip6 - full.d1_cmip5
full['dkge'] = full.kge_2012_cmip6 - full.kge_2012_cmip5

for col, lab in (('dr', 'r'), ('dd1', 'd1'), ('dkge', 'kge')):
    full['cls_' + lab] = np.where(full[col] > 0, 'higher',
                                  np.where(full[col] < 0, 'lower', 'tie'))
    full['cls2_' + lab] = np.where(full[col].round(2) > 0, 'higher',
                                   np.where(full[col].round(2) < 0, 'lower', 'indeterminate'))
full.to_csv(os.path.join(OUT, 'tab_class80.csv'), index=False)

# ------------------------------------------------------------ threshold counts
def cnt(series, op, thr):
    return int({'gt': series > thr, 'ge': series >= thr,
                'lt': series < thr, 'le': series <= thr}[op].sum())


rows = []
for gen in ('cmip5', 'cmip6'):
    r = full['pearson_r_%s' % gen]
    d1 = full['d1_%s' % gen]
    k = full['kge_2012_%s' % gen]
    for op, thr in (('gt', 0.60), ('gt', 0.70), ('gt', 0.80)):
        rows.append(dict(gen=gen, metric='r', rule='>%.2f' % thr, count=cnt(r, op, thr)))
    for op, thr in (('lt', 0.20), ('gt', 0.40), ('gt', 0.50), ('gt', 0.60)):
        rows.append(dict(gen=gen, metric='d1', rule='>%.2f' % thr if op == 'gt' else '<%.2f' % thr,
                         count=cnt(d1, op, thr)))
    for op, thr in (('lt', 0.0), ('gt', 0.20), ('gt', 0.50)):
        rows.append(dict(gen=gen, metric='KGE', rule='>%.2f' % thr if op == 'gt' else '<%.2f' % thr,
                         count=cnt(k, op, thr)))
for met in ('r', 'd1', 'kge'):
    rows.append(dict(gen='CMIP6>CMIP5', metric=met, rule='n higher',
                     count=int((full['cls_' + met] == 'higher').sum())))
    rows.append(dict(gen='CMIP6>CMIP5', metric=met, rule='n lower',
                     count=int((full['cls_' + met] == 'lower').sum())))
cc = pd.DataFrame(rows)
cc.to_csv(os.path.join(OUT, 'tab_counts.csv'), index=False)

# ------------------------------------------------------------------- report
print('=' * 72)
print('NATIONAL (cosine-weighted mean of per-cell metrics)')
print(lv1[lv1.code == 'CN'].to_string(index=False, float_format=lambda x: '%.4f' % x))
print('\nPRIMARY REGIONS')
for met in ('r', 'd1', 'kge'):
    sub = lv1[(lv1.metric == met) & (lv1.code != 'CN')]
    print('  %-3s ' % met + '  '.join('%s %.2f/%.2f' % (x.code, x.cmip5, x.cmip6)
                                     for x in sub.itertuples()))
print('\nTHRESHOLD COUNTS')
print(cc.to_string(index=False))
print('\n80-REGION CLASSIFICATION OF Dr')
print('  full precision : higher %d, lower %d, tie %d'
      % ((full.dr > 0).sum(), (full.dr < 0).sum(), (full.dr == 0).sum()))
print('  at 2 dp        : higher %d, lower %d, indeterminate %d'
      % ((full.dr.round(2) > 0).sum(), (full.dr.round(2) < 0).sum(), (full.dr.round(2) == 0).sum()))
print('  regions rounding to 0.00 at 2 dp:')
for x in full[full.dr.round(2) == 0].sort_values('dr').itertuples():
    print('    %s  %-14s r5=%.6f r6=%.6f  Dr=%+.6f' %
          (x.code, x.name_cn, x.pearson_r_cmip5, x.pearson_r_cmip6, x.dr))
print('\n  -> to match the manuscript (67 higher / 12 lower / 1 unclassified),')
print('     the single unclassified region must be the negative one that rounds to zero.')
