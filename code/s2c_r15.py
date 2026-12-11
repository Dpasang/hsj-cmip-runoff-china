"""Stage 2c: full regional table with the paper's aggregation convention; resolve R1-5."""
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

OUT = C.OUT
rid2 = np.load(os.path.join(OUT, 'rid_WRR2.npy'))
rid1 = np.load(os.path.join(OUT, 'rid_WRR1.npy'))
codes2 = open(os.path.join(OUT, 'codes_WRR2.txt')).read().split()
codes1 = open(os.path.join(OUT, 'codes_WRR1.txt')).read().split()

with xr.open_dataset(os.path.join(C.D, 'dataset', 'CNRDv1.0_mon_1961-2005.nc')) as ds:
    lat = ds.lat.values
W = np.repeat(np.cos(np.deg2rad(lat))[:, None], rid2.shape[1], axis=1)


def agg(field, rid, codes):
    out = {}
    for i, c in enumerate(codes):
        m = (rid == i + 1) & np.isfinite(field)
        out[c] = float((field[m] * W[m]).sum() / W[m].sum()) if m.sum() else np.nan
    return out


res = {}
for gen in ['cmip5', 'cmip6']:
    with xr.open_dataset(os.path.join(C.D, 'rlts', gen + '_hydroeval.nc')) as ds:
        res[gen] = {k: agg(ds[gen + '_' + k].values, rid2, codes2)
                    for k in ['pearson_r', 'd1', 'kge_2012']}

names = pd.read_csv(os.path.join(OUT, 'cells_per_region.csv'))
tab = names.copy()
for gen in ['cmip5', 'cmip6']:
    for k in ['pearson_r', 'd1', 'kge_2012']:
        tab['%s_%s' % (k, gen)] = [res[gen][k][c] for c in tab.code]

for k in ['pearson_r', 'd1', 'kge_2012']:
    tab['d_' + k] = tab['%s_cmip6' % k] - tab['%s_cmip5' % k]

tab.to_csv(os.path.join(OUT, 'regional_metrics_full.csv'), index=False)

print('== paper cross-checks (secondary regions, n=80) ==')
r5, r6 = tab['pearson_r_cmip5'], tab['pearson_r_cmip6']
print('CMIP5 r>0.60: %d (paper 25) ; r>0.70: %d (paper 4)' % ((r5 > 0.60).sum(), (r5 > 0.70).sum()))
print('CMIP6 r>0.70: %d ; r>=0.70: %d' % ((r6 > 0.70).sum(), (r6 >= 0.70).sum()))
d1_5, d1_6 = tab['d1_cmip5'], tab['d1_cmip6']
print('CMIP5 d1<0.20: %d (paper 4) ; d1>0.40: %d (paper 54) ; >0.50: %d (24) ; >0.60: %d (4)' % (
    (d1_5 < 0.20).sum(), (d1_5 > 0.40).sum(), (d1_5 > 0.50).sum(), (d1_5 > 0.60).sum()))
print('CMIP6 d1<0.20: %d (paper 1) ; >0.40: %d (55) ; >0.50: %d (36) ; >0.60: %d (13)' % (
    (d1_6 < 0.20).sum(), (d1_6 > 0.40).sum(), (d1_6 > 0.50).sum(), (d1_6 > 0.60).sum()))
k5, k6 = tab['kge_2012_cmip5'], tab['kge_2012_cmip6']
print('CMIP5 KGE<0: %d (paper 37) ; >0.20: %d (27) ; >0.50: %d (6)' % (
    (k5 < 0).sum(), (k5 > 0.20).sum(), (k5 > 0.50).sum()))
print('CMIP6 KGE<0: %d (paper 34) ; >0.20: %d (28) ; >0.50: %d (7)' % (
    (k6 < 0).sum(), (k6 > 0.20).sum(), (k6 > 0.50).sum()))

print('\n== R1-5: correlation change counts ==')
dr = tab['d_pearson_r']
print('higher %d ; lower %d ; rounded diff == 0.00 : %d' % (
    (dr > 0).sum(), (dr < 0).sum(), (dr.round(2) == 0).sum()))
print('paper states 67 higher, 12 lower, 1 unclassified')
print('\nregions whose difference rounds to 0.00:')
print(tab.loc[dr.round(2) == 0, ['code', 'name_cn', 'pearson_r_cmip5', 'pearson_r_cmip6', 'd_pearson_r']].to_string(index=False))
print('\nsmallest |difference|:')
print(tab.reindex(dr.abs().sort_values().index).head(6)[
    ['code', 'name_cn', 'pearson_r_cmip5', 'pearson_r_cmip6', 'd_pearson_r']].to_string(index=False))

print('\n== R1-5: F01 ==')
print(tab.loc[tab.code == 'F01', ['code', 'name_cn', 'pearson_r_cmip5', 'pearson_r_cmip6', 'd_pearson_r']].to_string(index=False))
print('\nregions with CMIP6 r > 0.70:')
print(tab.loc[r6 > 0.70, ['code', 'name_cn', 'pearson_r_cmip6']].sort_values('pearson_r_cmip6', ascending=False).to_string(index=False))

print('\n== other count checks ==')
print('d1 higher %d lower %d (paper 59/21)' % ((tab['d_d1'] > 0).sum(), (tab['d_d1'] < 0).sum()))
print('KGE higher %d lower %d (paper 61/19)' % ((tab['d_kge_2012'] > 0).sum(), (tab['d_kge_2012'] < 0).sum()))
