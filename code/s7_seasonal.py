"""Stage 7: seasonal-cycle skill decomposition.

Decomposes the total monthly correlation into
  (a) climatological annual-cycle skill  r_clim   (12-month climatology, per cell)
  (b) seasonal-mean skill retaining the annual cycle  r_seas_raw   (176 values)
  (c) seasonal-anomaly skill  r_seas_anom  (176 values, season means removed)
  (d) annual-mean anomaly skill  r_annual_anom
plus the amplitude ratio of the annual cycle and the peak-month offset.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import D, OUT, load_series, region_series, national_series, pearson  # noqa: E402

NY = 45          # 1961-2005
NS = 44          # 1962-2005, wrapped DJF


def corr_field(a, b):
    """Per-cell Pearson r along axis 0 for (n, lat, lon) fields."""
    a = a.astype('float64')
    b = b.astype('float64')
    ok = np.isfinite(a).all(0) & np.isfinite(b).all(0)
    a0 = a - a.mean(0)
    b0 = b - b.mean(0)
    num = np.einsum('ijk,ijk->jk', a0, b0)
    den = np.sqrt(np.einsum('ijk,ijk->jk', a0, a0) * np.einsum('ijk,ijk->jk', b0, b0))
    with np.errstate(invalid='ignore', divide='ignore'):
        r = num / den
    r[~ok] = np.nan
    r[den == 0] = np.nan
    return r


def clim_field(v):
    """(NY*12, lat, lon) -> (12, lat, lon) mean annual cycle."""
    return v[: NY * 12].reshape(NY, 12, v.shape[1], v.shape[2]).mean(0)


def seasonal_field(v):
    """Wrapped seasons for 1962-2005 -> (NS, 4, lat, lon)."""
    out = np.empty((NS, 4) + v.shape[1:], dtype='float64')
    for k, y in enumerate(range(1, NS + 1)):
        out[k, 0] = (v[(y - 1) * 12 + 11] + v[y * 12] + v[y * 12 + 1]) / 3.0   # DJF
        out[k, 1] = v[y * 12 + 2: y * 12 + 5].mean(0)                          # MAM
        out[k, 2] = v[y * 12 + 5: y * 12 + 8].mean(0)                          # JJA
        out[k, 3] = v[y * 12 + 8: y * 12 + 11].mean(0)                         # SON
    return out


def annual_field(v):
    return v[: NY * 12].reshape(NY, 12, v.shape[1], v.shape[2]).mean(1)


def wmean(field, coslat):
    """Cosine-latitude weighted spatial mean of a per-cell field."""
    w = np.repeat(coslat[:, None], field.shape[1], axis=1)
    m = np.isfinite(field)
    if not m.any():
        return np.nan
    return float((field[m] * w[m]).sum() / w[m].sum())


def regmean(field, rid, codes, coslat):
    w = np.repeat(coslat[:, None], rid.shape[1], axis=1)
    out = {}
    for i, c in enumerate(codes):
        m = (rid == i + 1) & np.isfinite(field)
        out[c] = float((field[m] * w[m]).sum() / w[m].sum()) if m.any() else np.nan
    return out


def main():
    obs, lon, lat = load_series('cnrd', '1961-2005')
    c5, _, _ = load_series('cmip5', '1961-2005')
    c6, _, _ = load_series('cmip6', '1961-2005')
    coslat = np.cos(np.deg2rad(lat))
    rid = np.load(os.path.join(OUT, 'rid_WRR2.npy'))
    codes = [l.strip() for l in open(os.path.join(OUT, 'codes_WRR2.txt')) if l.strip()]

    o_clim, o_seas, o_ann = clim_field(obs), seasonal_field(obs), annual_field(obs)
    o_seas_anom = o_seas - o_seas.mean(0, keepdims=True)
    o_ann_anom = o_ann - o_ann.mean(0, keepdims=True)

    res = {'nat': {}, 'prim': {}, 'reg': {}, 'amp': {}}
    models = {'cmip5': c5, 'cmip6': c6}

    for name, v in models.items():
        m_clim, m_seas, m_ann = clim_field(v), seasonal_field(v), annual_field(v)
        m_seas_anom = m_seas - m_seas.mean(0, keepdims=True)
        m_ann_anom = m_ann - m_ann.mean(0, keepdims=True)

        # (a) annual-cycle climatology
        r_clim = corr_field(m_clim, o_clim)
        # (b) seasonal means retaining the annual cycle
        r_sraw = corr_field(m_seas.reshape(NS * 4, *m_seas.shape[2:]),
                            o_seas.reshape(NS * 4, *o_seas.shape[2:]))
        # (c) seasonal anomalies, all seasons pooled
        r_sanom = corr_field(m_seas_anom.reshape(NS * 4, *m_seas.shape[2:]),
                             o_seas_anom.reshape(NS * 4, *o_seas.shape[2:]))
        # (c') per-season anomaly
        r_by_season = {}
        for si, sname in enumerate(['DJF', 'MAM', 'JJA', 'SON']):
            r_by_season[sname] = corr_field(m_seas_anom[:, si], o_seas_anom[:, si])
        # (d) annual anomaly
        r_a = corr_field(m_ann_anom, o_ann_anom)
        # amplitude of the annual cycle
        amp_o = np.nanmax(o_clim, 0) - np.nanmin(o_clim, 0)
        amp_m = np.nanmax(m_clim, 0) - np.nanmin(m_clim, 0)
        with np.errstate(invalid='ignore', divide='ignore'):
            amp_ratio = amp_m / amp_o

        res['nat'][name] = dict(
            r_clim=wmean(r_clim, coslat),
            r_seas_raw=wmean(r_sraw, coslat),
            r_seas_anom=wmean(r_sanom, coslat),
            r_annual_anom=wmean(r_a, coslat),
            amp_ratio=wmean(amp_ratio, coslat),
            per_season={k: wmean(vv, coslat) for k, vv in r_by_season.items()},
        )
        res['reg'][name] = {
            'r_clim': regmean(r_clim, rid, codes, coslat),
            'r_seas_anom': regmean(r_sanom, rid, codes, coslat),
            'r_seas_raw': regmean(r_sraw, rid, codes, coslat),
            'r_annual_anom': regmean(r_a, rid, codes, coslat),
            'amp_ratio': regmean(amp_ratio, rid, codes, coslat),
        }
        for k in ['r_clim', 'r_seas_raw', 'r_seas_anom', 'r_annual_anom']:
            arr = locals()[{'r_clim': 'r_clim', 'r_seas_raw': 'r_sraw',
                            'r_seas_anom': 'r_sanom', 'r_annual_anom': 'r_a'}[k]]
            res.setdefault('fields', {}).setdefault(k, {})[name] = wmean(arr, coslat)
        print(name, 'done', flush=True)

    json.dump(res, open(os.path.join(OUT, 'stage7_seasonal.json'), 'w'), indent=1)
    print('\n--- national (cosine-weighted mean of per-cell r) ---')
    for name in ['cmip5', 'cmip6']:
        d = res['nat'][name]
        print(f"{name}: r_clim={d['r_clim']:.4f}  r_seas_raw={d['r_seas_raw']:.4f}  "
              f"r_seas_anom={d['r_seas_anom']:.4f}  r_annual_anom={d['r_annual_anom']:.4f}  "
              f"amp_ratio={d['amp_ratio']:.3f}")
        print('   per-season anom:', {k: round(v, 4) for k, v in d['per_season'].items()})


if __name__ == '__main__':
    main()
