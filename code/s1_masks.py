import os

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from shapely.geometry import Point

D = os.environ.get('HSJ_DATA', '/data/ninglk/data02/HSJ_CMIP5_CMIP6/data')
G = os.environ.get('HSJ_GEODATA', '/data/ninglk/data02/HSJ_CMIP5_CMIP6/geodata')
OUT = os.environ.get('HSJ_OUT', '/data/ninglk/data02/HSJ_CMIP5_CMIP6/rev2026/out')

os.makedirs(OUT, exist_ok=True)

# reference grid
with xr.open_dataset(os.path.join(D, 'dataset', 'CNRDv1.0_mon_1961-2005.nc')) as ds:
    lon = ds.lon.values
    lat = ds.lat.values
print('grid', lon.shape, lat.shape, 'lon', lon.min(), lon.max(), 'lat', lat.min(), lat.max())

LON, LAT = np.meshgrid(lon, lat)
pts = gpd.GeoDataFrame(
    {'cell': np.arange(LON.size)},
    geometry=[Point(x, y) for x, y in zip(LON.ravel(), LAT.ravel())],
    crs='EPSG:4326',
)

for name, level in [('WRR1', 1), ('WRR2', 2)]:
    gdf = gpd.read_file(os.path.join(G, name + '.shp')).to_crs('EPSG:4326')
    gdf['code'] = gdf['WRRCD'].str[:3]
    joined = gpd.sjoin(pts, gdf[['code', 'WRRNM', 'geometry']], how='left', predicate='within')
    joined = joined[~joined.index.duplicated(keep='first')]
    codes = joined['code'].fillna('').values
    rid = np.zeros(LON.size, dtype='int16')
    names = sorted([c for c in gdf['code'].unique()])
    lookup = {c: i + 1 for i, c in enumerate(names)}
    for c, i in lookup.items():
        rid[codes == c] = i
    rid = rid.reshape(LON.shape)
    np.save(os.path.join(OUT, 'rid_%s.npy' % name), rid)
    with open(os.path.join(OUT, 'codes_%s.txt' % name), 'w') as fh:
        for c in names:
            fh.write(c + '\n')
    print(name, 'polygons', len(gdf), 'codes', len(names), 'cells assigned', int((rid > 0).sum()))
    cnt = pd.Series(rid[rid > 0].ravel()).value_counts().sort_index()
    nm = dict(zip(gdf['code'], gdf['WRRNM']))
    if level == 2:
        tab = pd.DataFrame({'code': names,
                            'name_cn': [nm[c] for c in names],
                            'ncell': [int(cnt.get(lookup[c], 0)) for c in names]})
        tab.to_csv(os.path.join(OUT, 'cells_per_region.csv'), index=False)
        print(tab.to_string())
