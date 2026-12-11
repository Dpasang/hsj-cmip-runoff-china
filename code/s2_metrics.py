"""Stage 2: reproduce the submitted national and regional metrics."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

OUT = C.OUT
rid2 = np.load(os.path.join(OUT, 'rid_WRR2.npy'))
rid1 = np.load(os.path.join(OUT, 'rid_WRR1.npy'))
codes2 = open(os.path.join(OUT, 'codes_WRR2.txt')).read().split()
codes1 = open(os.path.join(OUT, 'codes_WRR1.txt')).read().split()

v5, lon, lat = C.load_series('cmip5')
v6, _, _ = C.load_series('cmip6')
vo, _, _ = C.load_series('cnrd')
coslat = np.cos(np.deg2rad(lat))

print('shapes', v5.shape, v6.shape, vo.shape)
print('nan frac  cnrd %.4f  cmip5 %.4f  cmip6 %.4f' % (
    np.isnan(vo).mean(), np.isnan(v5).mean(), np.isnan(v6).mean()))

nat = {}
for nm, v in [('cnrd', vo), ('cmip5', v5), ('cmip6', v6)]:
    nat[nm] = C.national_series(v, coslat)

print('\n== national, raw monthly ==')
for gen in ['cmip5', 'cmip6']:
    s, o = nat[gen], nat['cnrd']
    print('  %s  r=%.3f  d1=%.3f  KGE=%.3f  mean_s=%.2f mean_o=%.2f' % (
        gen, C.pearson(s, o), C.d1(s, o), C.kge2012(s, o), np.nanmean(s), np.nanmean(o)))

rows = []
for lvl, rid, codes in [(1, rid1, codes1), (2, rid2, codes2)]:
    ser = {nm: C.region_series(v, rid, codes, coslat) for nm, v in
           [('cnrd', vo), ('cmip5', v5), ('cmip6', v6)]}
    for c in codes:
        row = {'level': lvl, 'code': c}
        for gen in ['cmip5', 'cmip6']:
            s, o = ser[gen][c], ser['cnrd'][c]
            row['r_' + gen] = C.pearson(s, o)
            row['d1_' + gen] = C.d1(s, o)
            row['kge_' + gen] = C.kge2012(s, o)
        rows.append(row)
tab = pd.DataFrame(rows)
tab.to_csv(os.path.join(OUT, 'stage2_regional.csv'), index=False)

t2 = tab[tab.level == 2].set_index('code')
print('\n== secondary: r distribution ==')
for gen in ['cmip5', 'cmip6']:
    r = t2['r_' + gen]
    print('  %s  >0.60: %d   >0.70: %d   >=0.70: %d   min %.3f' % (
        gen, (r > 0.60).sum(), (r > 0.70).sum(), (r >= 0.70).sum(), r.min()))

dr = t2['r_cmip6'] - t2['r_cmip5']
print('\n== secondary r difference ==')
print('  higher: %d   lower: %d   zero(rounded 2dp): %d' % (
    (dr > 0).sum(), (dr < 0).sum(), (dr.round(2) == 0).sum()))
print('  regions rounding to 0.00:', list(dr.round(2)[dr.round(2) == 0].index))
print('  smallest |dr| values:')
print(dr.abs().sort_values().head(8).to_string())

dd1 = t2['d1_cmip6'] - t2['d1_cmip5']
dk = t2['kge_cmip6'] - t2['kge_cmip5']
print('\n== counts used in the paper ==')
print('  d1 higher %d lower %d ; KGE higher %d lower %d' % (
    (dd1 > 0).sum(), (dd1 < 0).sum(), (dk > 0).sum(), (dk < 0).sum()))

print('\n== F01 detail ==')
for c in ['F01', 'F02', 'F03', 'J01', 'J02', 'J03', 'H01']:
    print('  %s  r5=%.5f  r6=%.5f  diff=%.5f' % (
        c, t2.loc[c, 'r_cmip5'], t2.loc[c, 'r_cmip6'], dr.loc[c]))
