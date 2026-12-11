import geopandas as gpd

G = '/data/ninglk/data02/HSJ_CMIP5_CMIP6/geodata'

for name in ['WRR1', 'WRR2']:
    gdf = gpd.read_file('%s/%s.shp' % (G, name))
    print('=' * 60)
    print(name, 'features =', len(gdf), 'crs =', gdf.crs)
    print('columns:', list(gdf.columns))
    print(gdf.drop(columns='geometry').head(15).to_string())
