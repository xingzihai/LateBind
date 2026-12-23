import pandas as pd, numpy as np
from scipy.stats import t
d=pd.read_csv('route.csv')
g=['kind','n','sd']
a=d.pivot(index=g+['seed'],columns='model',values='all')
x=a.groupby(level=g).mean()
x['flag']=d[d.model=='hybrid'].groupby(g).guard_end.mean()
for m in ('core24','pre24','cap05'):
    dx=(a.hybrid-a[m]).groupby(level=g)
    x[m+'_diff']=dx.mean()
    x[m+'_half95']=dx.std()*t.ppf(.975,11)/np.sqrt(12)
print(x.round(4).to_string())
x.to_csv('route_summary.csv')
