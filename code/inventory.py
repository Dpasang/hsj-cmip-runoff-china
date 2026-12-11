import glob
import os
import re

import xarray as xr

D = '/data/ninglk/data02/HSJ_CMIP5_CMIP6/data'

pat = re.compile(r'mrro_Lmon_(?P<model>.+?)_historical_(?P<variant>r\d+i\d+p\d+(?:f\d+)?)(?:_(?P<grid>g[nl]|gr\d*|gn\d*))?_(?P<period>\d{6}-\d{6})\.nc$')

for sub in ['cmip5mrro', 'cmip6mrro']:
    files = sorted(glob.glob(os.path.join(D, sub, '*.nc')))
    print('=' * 70)
    print(sub, 'n =', len(files))
    for f in files:
        m = pat.match(os.path.basename(f))
        if m:
            print('  %-28s %-12s %-6s %s' % (m.group('model'), m.group('variant'), m.group('grid') or '-', m.group('period')))
        else:
            print('  UNPARSED', os.path.basename(f))

print('=' * 70)
print('global attributes of one file')
f0 = sorted(glob.glob(os.path.join(D, 'cmip5mrro', '*.nc')))[0]
with xr.open_dataset(f0) as ds:
    for k, v in ds.attrs.items():
        s = str(v)
        print(' ', k, '=', s[:300])
