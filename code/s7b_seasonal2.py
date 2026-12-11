"""Stage 7b: interpretable seasonal-cycle diagnostics on region-mean series.

For the national domain and each water-resource region, build the cosine-weighted
mean monthly series, then report:
  r_monthly   correlation of the raw 540-month series
  r_clim      correlation of the 12-month climatology
  r_seas_anom correlation of seasonal anomalies (176 values)
  amp_ratio   amplitude of the model annual cycle / that of CNRD
  peak_shift  offset in months between the model and observed wettest month
  peak_agree  (national only) fraction of cells sharing the observed peak month
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import D, OUT, load_series, region_series, national_series, pearson  # noqa: E402

NY = 45
NS = 44


def clim12(s):
    return s[: NY * 12].reshape(NY, 12).mean(0)


def seas_anom(s):
    """176 seasonal anomalies for 1962-2005, wrapped DJF."""
    out = np.empty((NS, 4))
    for k, y in enumerate(range(1, NS + 1)):
        out[k, 0] = (s[(y - 1) * 12 + 11] + s[y * 12] + s[y * 12 + 1]) / 3.0
        out[k, 1] = s[y * 12 + 2: y * 12 + 5].mean()
        out[k, 2] = s[y * 12 + 5: y * 12 + 8].mean()
        out[k, 3] = s[y * 12 + 8: y * 12 + 11].mean()
    return out - out.mean(0, keepdims=True)


def ann_anom(s):
    a = s[: NY * 12].reshape(NY, 12).mean(1)
    return a - a.mean()


def diag(ms, os_):
    if not (np.isfinite(ms).all() and np.isfinite(os_).all()):
        return None
    cm, co = clim12(ms), clim12(os_)
    am, ao = cm.max() - cm.min(), co.max() - co.min()
    pm, po = int(cm.argmax()) + 1, int(co.argmax()) + 1
    shift = (pm - po)
    shift = (shift + 6) % 12 - 6          # shortest signed offset, months
    return dict(
        r_monthly=pearson(ms, os_),
        r_clim=pearson(cm, co),
        r_seas_anom=pearson(seas_anom(ms).ravel(), seas_anom(os_).ravel()),
        r_annual_anom=pearson(ann_anom(ms), ann_anom(os_)),
        amp_ratio=float(am / ao) if ao > 0 else np.nan,
        peak_model=pm, peak_obs=po, peak_shift=shift,
    )


def main():
    obs, lon, lat = load_series('cnrd', '1961-2005')
    c5, _, _ = load_series('cmip5', '1961-2005')
    c6, _, _ = load_series('cmip6', '1961-2005')
    coslat = np.cos(np.deg2rad(lat))
    rid = np.load(os.path.join(OUT, 'rid_WRR2.npy'))
    codes = [l.strip() for l in open(os.path.join(OUT, 'codes_WRR2.txt')) if l.strip()]

    out = {'nat': {}, 'reg': {}}
    o_nat = national_series(obs, coslat)
    for name, v in (('cmip5', c5), ('cmip6', c6)):
        out['nat'][name] = diag(national_series(v, coslat), o_nat)
        o_reg = region_series(obs, rid, codes, coslat)
        m_reg = region_series(v, rid, codes, coslat)
        out['reg'][name] = {c: diag(m_reg[c], o_reg[c]) for c in codes}
        print(name, 'national:', {k: (round(x, 4) if isinstance(x, float) else x)
                                  for k, x in out['nat'][name].items()}, flush=True)

    # peak-month agreement per cell, and r_clim restricted to wet cells
    o_clim = obs[: NY * 12].reshape(NY, 12, *obs.shape[1:]).mean(0)
    o_peak = o_clim.argmax(0) + 1
    o_amp = o_clim.max(0) - o_clim.min(0)
    o_ann = obs[: NY * 12].reshape(NY, 12, *obs.shape[1:]).mean(1).mean(0)
    wet = o_ann > 100.0
    print('\nwet cells (obs annual runoff > 100 mm/yr): %d of %d'
          % (wet.sum(), np.isfinite(o_ann).sum()))

    extra = {}
    for name, v in (('cmip5', c5), ('cmip6', c6)):
        m_clim = v[: NY * 12].reshape(NY, 12, *v.shape[1:]).mean(0)
        m_peak = m_clim.argmax(0) + 1
        valid = np.isfinite(o_peak) & np.isfinite(m_peak)
        agree = (m_peak == o_peak) & valid
        # per-cell r_clim
        a = m_clim - m_clim.mean(0)
        b = o_clim - o_clim.mean(0)
        num = np.einsum('ijk,ijk->jk', a, b)
        den = np.sqrt(np.einsum('ijk,ijk->jk', a, a) * np.einsum('ijk,ijk->jk', b, b))
        with np.errstate(invalid='ignore', divide='ignore'):
            r_clim = num / den
        r_clim[den == 0] = np.nan
        w = np.repeat(coslat[:, None], r_clim.shape[1], axis=1)
        mw = wet & np.isfinite(r_clim)
        extra[name] = dict(
            peak_agree_frac=float(agree.sum() / valid.sum()),
            peak_within1=float(((np.abs(((m_peak - o_peak + 6) % 12) - 6) <= 1)
                                & valid).sum() / valid.sum()),
            r_clim_wet=float((r_clim[mw] * w[mw]).sum() / w[mw].sum()),
            r_clim_all=float((r_clim[np.isfinite(r_clim)] *
                              w[np.isfinite(r_clim)]).sum() / w[np.isfinite(r_clim)].sum()),
            r_clim_median=float(np.nanmedian(r_clim)),
            r_clim_p10=float(np.nanpercentile(r_clim, 10)),
            r_clim_p90=float(np.nanpercentile(r_clim, 90)),
            frac_above_0_8=float(np.nansum(r_clim > 0.8) / np.isfinite(r_clim).sum()),
        )
        print(name, 'extra:', {k: round(x, 4) for k, x in extra[name].items()}, flush=True)
    out['extra'] = extra

    json.dump(out, open(os.path.join(OUT, 'stage7b_seasonal.json'), 'w'), indent=1)

    print('\n--- 10 primary regions (from the 80-region table, aggregated later) ---')
    for name in ('cmip5', 'cmip6'):
        print(name)
        for c in codes:
            d = out['reg'][name][c]
            if d:
                print(f"  {c}: r_mon={d['r_monthly']:+.3f} r_clim={d['r_clim']:+.3f} "
                      f"r_sa={d['r_seas_anom']:+.3f} amp={d['amp_ratio']:.2f} shift={d['peak_shift']:+d}")


if __name__ == '__main__':
    main()
