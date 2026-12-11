import glob
import os

import numpy as np
import xarray as xr

D = '/data/ninglk/data02/HSJ_CMIP5_CMIP6/data'

for gen, sub in [('cmip5', 'cmip5mrro0'), ('cmip6', 'cmip6mrro0')]:
    files = sorted(glob.glob(os.path.join(D, sub, '*.nc')))
    print(gen, 'n files =', len(files))
    ens = xr.open_dataset(os.path.join(D, 'dataset', gen + '_mrro0_ensmean_1961-2005.nc')).mrro
    ev = ens.values.astype('float64')
    acc = np.zeros_like(ev)
    n = 0
    for f in files:
        with xr.open_dataset(f) as ds:
            v = ds.mrro.values[:540].astype('float64')
        if v.shape[0] != 540:
            print('  skip', os.path.basename(f), v.shape)
            continue
        acc += v
        n += 1
    mymean = acc / n
    mask = np.isfinite(ev) & np.isfinite(mymean)
    diff = np.abs(ev[mask] - mymean[mask])
    print('  used n=%d  max|diff|=%.6g  mean|diff|=%.6g' % (n, diff.max(), diff.mean()))
    print('  nan frac: ensmean=%.4f  recomputed=%.4f' % (np.isnan(ev).mean(), np.isnan(mymean).mean()))
    print('  ensmean global mean=%.6g  recomputed global mean=%.6g' % (np.nanmean(ev), np.nanmean(mymean)))
