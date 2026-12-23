import pandas as pd,numpy as np
from scipy.stats import t
def stats(name,by):
 d=pd.read_csv(name+'.csv')
 tab=d.pivot(index=by+['seed'],columns='model',values='all')
 assert not tab.isna().any().any()
 out=tab.groupby(level=by).mean()
 print(out.round(4).to_string())
 if name=='repeat':
  for m,b in [('cap05','core'),('cap05','ia0.5'),('raw_pre','core')]:
   a=(tab[m]-tab[b]).groupby(level=by)
   print(m,b,pd.DataFrame({'diff':a.mean(),'half95':a.std()*t.ppf(.975,11)/np.sqrt(12)}))
 out.to_csv(name+'_summary.csv')
stats('repeat',['kind','n','sd'])
stats('guard',['kind','sd','g'])
stats('front',['condition'])
