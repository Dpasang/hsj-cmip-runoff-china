"""Stage 7c: per-model seasonal-cycle skill at the national scale.

Mirrors the per-model anomaly analysis so that the seasonal result is as
defensible as the deseasonalised result.
"""
import csv
import glob
import json
import os
import sys

import numpy as np
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import D, OUT, load_series, national_series, pearson  # noqa: E402

NY, NS = 45, 44


def clim12(s):
    return s[: NY * 12].reshape(NY, 12).mean(0)


def seas_anom(s):
    out = np.empty((NS, 4))
    for k, y in enumerate(range(1, NS + 1)):
        out[k, 0] = (s[(y - 1) * 12 + 11] + s[y * 12] + s[y * 12 + 1]) / 3.0
        out[k, 1] = s[y * 12 + 2: y * 12 + 5].mean()
        out[k, 2] = s[y * 12 + 5: y * 12 + 8].mean()
        out[k, 3] = s[y * 12 + 8: y * 12 + 11].mean()
    return out - out.mean(0, keepdims=True)


def natmean(v, coslat):
    """Cosine-latitude weighted national mean, dropping cells with any NaN."""
    ok = np.isfinite(v).all(axis=0)
    if ok.sum() < 100:
        return np.full(v.shape[0], np.nan)
    w = np.repeat(coslat[:, None], v.shape[2], axis=1)[ok]
    sub = v[:, ok]
    return (sub * w).sum(axis=1) / w.sum()


def main():
    obs, lon, lat = load_series('cnrd', '1961-2005')
    coslat = np.cos(np.deg2rad(lat))
    o = natmean(obs, coslat)
    o_clim, o_sa = clim12(o), seas_anom(o)
    o_amp = o_clim.max() - o_clim.min()
    o_peak = int(o_clim.argmax()) + 1

    rows = []
    for gen, folder in (('CMIP5', 'cmip5mrro0'), ('CMIP6', 'cmip6mrro0')):
        for f in sorted(glob.glob(os.path.join(D, folder, '*.nc'))):
            b = os.path.basename(f)
            model = b.split('_')[2]
            variant = b.split('_')[4] if len(b.split('_')) > 4 else ''
            with xr.open_dataset(f) as ds:
                v = ds.mrro.values[: NY * 12].astype('float64')
            s = natmean(v, coslat)
            if not np.isfinite(s).all():
                rows.append(dict(gen=gen, model=model, variant=variant, ok=False))
                continue
            c = clim12(s)
            amp = c.max() - c.min()
            peak = int(c.argmax()) + 1
            shift = (peak - o_peak + 6) % 12 - 6
            rows.append(dict(
                gen=gen, model=model, variant=variant, ok=True,
                r_clim=pearson(c, o_clim),
                r_seas_anom=pearson(seas_anom(s).ravel(), o_sa.ravel()),
                amp_ratio=float(amp / o_amp),
                peak_model=peak, peak_shift=shift,
            ))

    with open(os.path.join(OUT, 'per_model_seasonal.csv'), 'w', newline='') as fh:
        cols = ['gen', 'model', 'variant', 'ok', 'r_clim', 'r_seas_anom',
                'amp_ratio', 'peak_model', 'peak_shift']
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow(r)

    for gen in ('CMIP5', 'CMIP6'):
        ok = [r for r in rows if r['gen'] == gen and r.get('ok')]
        rc = np.array([r['r_clim'] for r in ok])
        rs = np.array([r['r_seas_anom'] for r in ok])
        ar = np.array([r['amp_ratio'] for r in ok])
        sh = np.array([r['peak_shift'] for r in ok])
        print(f"\n{gen}: n={len(ok)} of {sum(1 for r in rows if r['gen']==gen)}")
        print(f"  r_clim      mean={rc.mean():.4f} median={np.median(rc):.4f} "
              f"min={rc.min():.4f} max={rc.max():.4f}  >0.90: {(rc>0.90).sum()}")
        print(f"  r_seas_anom mean={rs.mean():.4f} median={np.median(rs):.4f} "
              f"max={rs.max():.4f}  |r|>0.20: {(np.abs(rs)>0.20).sum()}")
        print(f"  amp_ratio   mean={ar.mean():.3f} min={ar.min():.3f} max={ar.max():.3f}")
        print(f"  peak_shift  exact={np.sum(sh==0)}/{len(sh)}  within1={np.sum(np.abs(sh)<=1)}/{len(sh)}")
        print(f"  peak months: {sorted(set(int(r['peak_model']) for r in ok))}")
    print('\nobs peak month =', o_peak)


if __name__ == '__main__':
    main()
