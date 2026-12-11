"""Stage 7e: seasonal-cycle diagnostics for the 10 primary water-resource regions.

Uses the WRR1 masks and the region-mean monthly series, matching the
convention of stage 7b so that the numbers are internally consistent.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT, load_series, region_series, pearson  # noqa: E402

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


def ann_anom(s):
    a = s[: NY * 12].reshape(NY, 12).mean(1)
    return a - a.mean()


def diag(ms, os_):
    cm, co = clim12(ms), clim12(os_)
    am, ao = cm.max() - cm.min(), co.max() - co.min()
    pm, po = int(cm.argmax()) + 1, int(co.argmax()) + 1
    return dict(
        r_monthly=pearson(ms, os_),
        r_clim=pearson(cm, co),
        r_seas_anom=pearson(seas_anom(ms).ravel(), seas_anom(os_).ravel()),
        r_annual_anom=pearson(ann_anom(ms), ann_anom(os_)),
        amp_ratio=float(am / ao) if ao > 0 else np.nan,
        peak_model=pm, peak_obs=po,
        peak_shift=(pm - po + 6) % 12 - 6,
    )


def main():
    obs, lon, lat = load_series('cnrd', '1961-2005')
    c5, _, _ = load_series('cmip5', '1961-2005')
    c6, _, _ = load_series('cmip6', '1961-2005')
    coslat = np.cos(np.deg2rad(lat))
    rid = np.load(os.path.join(OUT, 'rid_WRR1.npy'))
    codes = [l.strip() for l in open(os.path.join(OUT, 'codes_WRR1.txt')) if l.strip()]

    o_reg = region_series(obs, rid, codes, coslat)
    out = {}
    for name, v in (('cmip5', c5), ('cmip6', c6)):
        m_reg = region_series(v, rid, codes, coslat)
        out[name] = {c: diag(m_reg[c], o_reg[c]) for c in codes}
    json.dump(out, open(os.path.join(OUT, 'stage7e_primary.json'), 'w'), indent=1)

    hdr = f"{'reg':<6}{'r_mon5':>8}{'r_mon6':>8}{'rclim5':>8}{'rclim6':>8}" \
          f"{'rsa5':>8}{'rsa6':>8}{'amp5':>7}{'amp6':>7}{'sh5':>5}{'sh6':>5}"
    print(hdr)
    for c in codes:
        a, b = out['cmip5'][c], out['cmip6'][c]
        print(f"{c:<6}{a['r_monthly']:>8.3f}{b['r_monthly']:>8.3f}"
              f"{a['r_clim']:>8.3f}{b['r_clim']:>8.3f}"
              f"{a['r_seas_anom']:>8.3f}{b['r_seas_anom']:>8.3f}"
              f"{a['amp_ratio']:>7.2f}{b['amp_ratio']:>7.2f}"
              f"{a['peak_shift']:>5d}{b['peak_shift']:>5d}")


if __name__ == '__main__':
    main()
