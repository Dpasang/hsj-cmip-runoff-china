"""Stage 2b: aggregate per-cell metrics spatially (the convention used in the paper)."""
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
coslat = np.cos(np.deg2rad(lat))
W = np.repeat(coslat[:, None], rid2.shape[1], axis=1)


def agg(field, rid, codes):
    out = {}
    for i, c in enumerate(codes):
        m = (rid == i + 1) & np.isfinite(field)
        if m.sum() == 0:
            out[c] = np.nan
            continue
        out[c] = float((field[m] * W[m]).sum() / W[m].sum())
    return out


for gen in ['cmip5', 'cmip6']:
    with xr.open_dataset(os.path.join(C.D, 'rlts', gen + '_hydroeval.nc')) as ds:
        names = [v for v in ds.data_vars]
        r = ds[gen + '_pearson_r'].values
        d1 = ds[gen + '_d1'].values
        kge = ds[gen + '_kge_2012'].values
    print('=' * 60)
    print(gen, 'vars', len(names), 'shape', r.shape)
    if r.shape != rid2.shape:
        r = r.T
        d1 = d1.T
        kge = kge.T
        print('  transposed ->', r.shape)
    rn = float((r[np.isfinite(r)] * W[np.isfinite(r)]).sum() / W[np.isfinite(r)].sum())
    d1n = float((d1[np.isfinite(d1)] * W[np.isfinite(d1)]).sum() / W[np.isfinite(d1)].sum())
    kn = float((kge[np.isfinite(kge)] * W[np.isfinite(kge)]).sum() / W[np.isfinite(kge)].sum())
    print('  NATIONAL area-weighted mean of cell metrics: r=%.3f d1=%.3f KGE=%.3f' % (rn, d1n, kn))
    print('  unweighted mean r=%.3f' % np.nanmean(r))
    a1 = agg(r, rid1, codes1)
    print('  primary regions r:', {k: round(v, 2) for k, v in a1.items()})
    a2 = agg(r, rid2, codes2)
    for c in ['F01', 'F02', 'F03', 'J01', 'J02', 'J03', 'H01']:
        print('    %s r=%.4f' % (c, a2[c]))
    np.save(os.path.join(OUT, 'cellr_' + gen + '.npy'), r)
    np.save(os.path.join(OUT, 'celld1_' + gen + '.npy'), d1)
    np.save(os.path.join(OUT, 'cellkge_' + gen + '.npy'), kge)
