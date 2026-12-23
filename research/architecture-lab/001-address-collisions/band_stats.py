import pandas as pd,numpy as np
from scipy.stats import t
df=pd.read_csv('band.csv')
assert len(df)==480
df=df[df.step==400]
g=['kind','initial','sd']
m=df.groupby(g+['model'])[['all','edit','keep','acc']].mean()
print(m.round(4).to_string())
m.to_csv('band_means.csv')
d=df.pivot(index=g+['seed'],columns='model',values='all')
for m in ['P24','C24','B20']:
 a=(d['B24']-d[m]).groupby(level=g)
 print(m,pd.DataFrame({'diff':a.mean(),'half95':a.std()*t.ppf(.975,5)/np.sqrt(6)}))
print(d.loc['grid',0.,.6].to_string())
