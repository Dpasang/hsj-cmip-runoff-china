"""Shared helpers for the HSJ-2026-0867 revision analyses."""
import os

import numpy as np
import xarray as xr

D = os.environ.get('HSJ_DATA', '/data/ninglk/data02/HSJ_CMIP5_CMIP6/data')
OUT = os.environ.get('HSJ_OUT', '/data/ninglk/data02/HSJ_CMIP5_CMIP6/rev2026/out')


def load_series(name, period='1961-2005'):
    """Return (values[time,lat,lon], lon, lat) for a named field."""
    if name == 'cnrd':
        f = os.path.join(D, 'dataset', 'CNRDv1.0_mon_%s.nc' % period)
        var = 'qtot'
    elif name == 'cmip5':
        f = os.path.join(D, 'dataset', 'cmip5_mrro0_ensmean_%s.nc' % period)
        var = 'mrro'
    elif name == 'cmip6':
        f = os.path.join(D, 'dataset', 'cmip6_mrro0_ensmean_%s.nc' % period)
        var = 'mrro'
    else:
        raise ValueError(name)
    with xr.open_dataset(f) as ds:
        v = ds[var].values.astype('float64')
        lon = ds.lon.values
        lat = ds.lat.values
    return v, lon, lat


def region_series(v, rid, codes, coslat):
    """Cosine-latitude weighted regional mean series.

    v: (time, lat, lon). Returns dict code -> 1-D array.
    """
    nt = v.shape[0]
    flat = v.reshape(nt, -1)
    ridf = rid.ravel()
    w = np.repeat(coslat[:, None], rid.shape[1], axis=1).ravel()
    out = {}
    for i, c in enumerate(codes):
        m = (ridf == i + 1) & np.isfinite(flat[0])
        if m.sum() == 0:
            out[c] = np.full(nt, np.nan)
            continue
        ww = w[m]
        sub = flat[:, m]
        good = np.isfinite(sub).all(axis=1)
        s = np.full(nt, np.nan)
        s[good] = (sub[good] * ww).sum(axis=1) / ww.sum()
        out[c] = s
    return out


def national_series(v, coslat):
    nt = v.shape[0]
    flat = v.reshape(nt, -1)
    w = np.repeat(coslat[:, None], v.shape[2], axis=1).ravel()
    m = np.isfinite(flat[0])
    ww = w[m]
    sub = flat[:, m]
    good = np.isfinite(sub).all(axis=1)
    s = np.full(nt, np.nan)
    s[good] = (sub[good] * ww).sum(axis=1) / ww.sum()
    return s


def pearson(s, o):
    m = np.isfinite(s) & np.isfinite(o)
    if m.sum() < 3:
        return np.nan
    return float(np.corrcoef(s[m], o[m])[0, 1])


def d1(s, o):
    m = np.isfinite(s) & np.isfinite(o)
    s, o = s[m], o[m]
    if s.size < 3:
        return np.nan
    om = o.mean()
    den = np.abs(s - om).sum() + np.abs(o - om).sum()
    if den == 0:
        return np.nan
    return float(1.0 - np.abs(s - o).sum() / den)


def kge2012(s, o):
    m = np.isfinite(s) & np.isfinite(o)
    s, o = s[m], o[m]
    if s.size < 3:
        return np.nan
    r = np.corrcoef(s, o)[0, 1]
    mu_s, mu_o = s.mean(), o.mean()
    if mu_o == 0 or mu_s == 0:
        return np.nan
    beta = mu_s / mu_o
    sd_s, sd_o = s.std(ddof=1), o.std(ddof=1)
    if sd_o == 0:
        return np.nan
    gamma = (sd_s / mu_s) / (sd_o / mu_o)
    return float(1.0 - np.sqrt((r - 1) ** 2 + (beta - 1) ** 2 + (gamma - 1) ** 2))


def deseason(x):
    """Remove the mean monthly climatological cycle from a monthly series."""
    n = x.size
    if n % 12 != 0:
        raise ValueError('series length not a multiple of 12: %d' % n)
    a = x.reshape(-1, 12)
    return (a - np.nanmean(a, axis=0)).ravel()


def annual_mean(x):
    n = x.size
    return np.nanmean(x[: n // 12 * 12].reshape(-1, 12), axis=1)
