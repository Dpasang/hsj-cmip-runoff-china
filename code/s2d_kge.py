import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

tab = pd.read_csv(os.path.join(C.OUT, 'regional_metrics_full.csv'))
print('== top KGE regions ==')
for gen in ['cmip5', 'cmip6']:
    k = tab[['code', 'name_cn', 'kge_2012_' + gen]].sort_values('kge_2012_' + gen, ascending=False)
    print(gen)
    print(k.head(10).to_string(index=False))
print('\npaper names for CMIP5 KGE>0.50: B02, B04, B05, G01, H01, H03')
print(tab[tab.code.isin(['B02', 'B04', 'B05', 'G01', 'H01', 'H03'])][
    ['code', 'name_cn', 'kge_2012_cmip5', 'kge_2012_cmip6']].to_string(index=False))
print('\npaper names for CMIP6 KGE>0.50: F07, F09, H02, H03, H04, H05, H08')
print(tab[tab.code.isin(['F07', 'F09', 'H02', 'H03', 'H04', 'H05', 'H08'])][
    ['code', 'name_cn', 'kge_2012_cmip5', 'kge_2012_cmip6']].to_string(index=False))
print('\nKGE summary stats')
for gen in ['cmip5', 'cmip6']:
    k = tab['kge_2012_' + gen]
    print(gen, 'min %.2f max %.2f median %.2f' % (k.min(), k.max(), k.median()))
