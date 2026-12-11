# Runoff over China from CMIP5 to CMIP6 — analysis code and region geometries

Code and water-resource-region polygons accompanying the manuscript

> Li, C., Ning, L., and Luo, Y. Evaluation of CMIP5 and CMIP6 total runoff over China
> against CNRD v1.0, with attention to the seasonal cycle.
> *Hydrological Sciences Journal*, manuscript HSJ-2026-0867 (under revision).

The repository reproduces the regional statistics reported in the manuscript, including
the revision analyses: the deseasonalised evaluation, the seasonal-cycle decomposition,
the per-model assessment, the bootstrap confidence intervals, and the counts behind the
threshold statements.

---

## Contents

```
code/       analysis scripts (Python)
geodata/    WRR1.shp (10 primary regions), WRR2.shp (80 secondary regions)
```

## What is not included

The gridded runoff fields themselves are not redistributed here, for reasons of size and
licensing.

| Input | Source |
|---|---|
| CMIP5 / CMIP6 monthly total runoff (`mrro`, Lmon, historical) | ESGF, <https://esgf-node.llnl.gov/search/cmip6/> |
| CNRD v1.0 monthly natural runoff over China | National Tibetan Plateau Data Center, doi:10.11888/Atmos.tpdc.272864 |

The exact model set, realisation and dataset version used for each of the 54 simulations
is given in Table S1 of the manuscript. The scripts expect the preprocessed fields to be
laid out as described under *Input layout* below.

## Environment

Developed under Python 3.13 with numpy 2.3, xarray 2026.9, netCDF4 1.7 and geopandas 1.2.
A conda environment is sufficient:

```bash
conda create -n hsj python=3.13 numpy pandas xarray netCDF4 cftime geopandas shapely scipy
conda activate hsj
pip install -r requirements.txt
```

## Configuration

All paths are read from environment variables. The defaults reproduce the original
working environment, so the code runs unmodified there.

| Variable | Default | Meaning |
|---|---|---|
| `HSJ_DATA` | `/data/ninglk/data02/HSJ_CMIP5_CMIP6/data` | preprocessed runoff fields |
| `HSJ_OUT` | `/data/ninglk/data02/HSJ_CMIP5_CMIP6/rev2026/out` | outputs |
| `HSJ_GEODATA` | `/data/ninglk/data02/HSJ_CMIP5_CMIP6/geodata` | shapefiles |

To run elsewhere, point them at your own copies:

```bash
export HSJ_DATA=/path/to/data
export HSJ_OUT=/path/to/out
export HSJ_GEODATA=/path/to/repo/geodata
```

## Input layout

```
$HSJ_DATA/
├── dataset/
│   ├── CNRDv1.0_mon_1961-2005.nc          # variable qtot, mm month-1
│   ├── cmip5_mrro0_ensmean_1961-2005.nc   # variable mrro, mm month-1
│   └── cmip6_mrro0_ensmean_1961-2005.nc
├── cmip5mrro0/                            # per-model fields, 23 files
└── cmip6mrro0/                            # per-model fields, 31 files
```

Preprocessing of the raw ESGF files was carried out with CDO, in this order:

```bash
cdo -O -muldpm -mulc,86400 \
    -ifthen CNRD_mask.nc \
    -remapbil,cnrd.grid \
    -selyear,1961/2005 \
    in.nc out.nc
cdo setrtomiss,-1e20,0 -setmisstoc,0 out.nc out0.nc
cdo -O -ensmean out0/*.nc ensmean.nc
```

`-muldpm -mulc,86400` converts kg m-2 s-1 to mm month-1 using each model's own calendar;
`-remapbil` is the bilinear regridding to the 0.25° CNRD grid; the mask restricts all
fields to the same valid cells; negative values are set to zero before the ensemble mean
is taken. Note that the manuscript describes first-order conservative remapping for the
final analysis; the `-remapbil` step above was the operational choice in this archive and
the two differ only in how flux is distributed within a target cell.

## Pipeline

Run the scripts in the order below. Each writes into `$HSJ_OUT`.

| Script | Purpose | Output |
|---|---|---|
| `s1_masks.py` | rasterise WRR1/WRR2 onto the 0.25° grid | `rid_WRR1.npy`, `rid_WRR2.npy`, `codes_*.txt`, `cells_per_region.csv` |
| `s2_metrics.py` | region-mean-series r, d1, KGE | `regional_metrics_full.csv` |
| `s2b_cellagg.py` | per-cell metrics, cosine-latitude weighted to regions — the convention behind r = 0.40 / 0.44 | `stage2_regional.csv`, `cell*.npy` |
| `s2c_r15.py` | counts of regions above correlation thresholds | console |
| `s2d_kge.py` | KGE threshold counts | console |
| `s3_deseason.py` | deseasonalised evaluation (r, d1, KGE on monthly anomalies) | `stage3_deseason.json` |
| `s3b_diag.py` | variance diagnostics of the anomaly fields | console |
| `s4b_permode.py` | per-model national skill, raw and anomaly | `per_model_national.csv` |
| `s5_boot.py` | 200-draw year bootstrap, 90% CI; ESGF metadata | `bootstrap_regional.csv`, `model_metadata.csv` |
| `s6_tables.py` | region-level tables and threshold classifications | `tab_level1.csv`, `tab_class80.csv`, `tab_counts.csv` |
| `s7_seasonal.py` | decomposition into annual cycle and anomalies | `stage7_seasonal.json` |
| `s7b_seasonal2.py` | region-mean-series version, peak month, wet-cell subset | `stage7b_seasonal.json` |
| `s7c_permode_seasonal.py` | per-model seasonal skill | `per_model_seasonal.csv` |
| `s7d_context.py` | mean bias, detrended anomaly skill, critical r | `stage7d_context.json` |
| `s7e_primary.py` | the 10 primary regions | `stage7e_primary.json` |

Auxiliary scripts, not part of the numbered pipeline:

- `inventory.py` — parses model filenames and lists the 23 CMIP5 and 31 CMIP6 simulations.
- `check_ens.py` — verifies that each archived ensemble mean equals the arithmetic mean of
  the per-model files (maximum absolute difference 3.1e-5 for CMIP5 and 1.2e-4 for CMIP6,
  i.e. float32 rounding).
- `inspect_shp.py` — prints shapefile fields and geometry counts.

## Method notes

**Two different aggregation conventions appear in the code, and they are not
interchangeable.**

- `s2b_cellagg.py` computes a metric at every grid cell and then takes the cosine-latitude
  weighted mean of those per-cell values. This is the convention behind the national
  r = 0.401 (CMIP5) and 0.438 (CMIP6) quoted in the manuscript.
- `s2_metrics.py` and `s7b_seasonal2.py` first build a cosine-latitude weighted regional
  mean *series* and then compute the metric on that series. These values are higher
  (national r = 0.942 and 0.951) and answer a different question.

Reporting one in place of the other will produce apparently contradictory numbers.

**Ensemble smoothing.** The ensemble mean suppresses internal variability: the standard
deviation of the anomaly field is about one quarter of the observed value. This is why the
per-model assessment (`s4b_permode.py`, `s7c_permode_seasonal.py`) is the more defensible
evidence for statements about interannual skill, and why both are reported.

**Deseasonalisation** subtracts the 1961–2005 mean monthly climatology (45 years × 12
months) at each grid cell. **Seasonal anomalies** use wrapped DJF (December of the
preceding year plus January and February of the current year), giving 44 seasons over
1962–2005 and 176 values in total.

## Geodata

`WRR1.shp` holds the 10 primary and `WRR2.shp` the 80 secondary water-resource regions of
China, as polygon features (shape type 5). The attribute `WRRCD` carries the region code;
`s1_masks.py` uses its first three characters.

Coordinate reference system: the `.prj` declares a user-defined spheroid with
a = 6 378 140 m and 1/f = 298.257, which is the Krasovsky 1940 ellipsoid used with the
Beijing 1954 and Xi'an 1980 geographic systems. `s1_masks.py` reprojects to EPSG:4326
before rasterising. The resulting datum offset is of the order of 100 m, far below the
0.25° (about 28 km) grid spacing, so region assignment is unaffected — but the coordinates
should not be treated as WGS84 for surveying or for fine-scale mapping.

**Provenance and permitted use.** The polygons are a digitised version of the national
water-resources zoning (全国水资源分区). The archived copies were derived in 2010–2013
from a working vector copy, not from an authoritative published edition, and they carry no
map approval number (审图号). They are provided here so that the regional aggregation in
the manuscript can be reproduced.

They are intended for spatial aggregation and statistical analysis only. They are **not** a
cartographic product: do not use them as a base map, do not present their outer boundary as
a national boundary, and note that any map published from them falls under Chinese map
review requirements. See `geodata/NOTICE.md`.

## Licence

Code: MIT, see `LICENSE`.
Geodata: see `geodata/NOTICE.md`; the MIT licence does not extend to the shapefiles.

## Contact

Like Ning (corresponding author), Ministry of Education Key Laboratory for Earth System
Modeling, Department of Earth System Science, Tsinghua University.
