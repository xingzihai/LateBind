import pandas as pd, numpy as np
from scipy.stats import t
df=pd.read_csv('panel.csv')
assert len(df)==12*12*15
avg=df.groupby(['condition','model'])[['pre','all','joint','edit','stale','keep','acc','drift','mse']].mean()
tot=df.groupby(['condition','model'])[['damage','at_risk']].sum()
avg['damage_rate']=tot.damage/tot.at_risk
avg.to_csv('means.csv')
print(avg['all'].unstack().round(3).to_string())
print(avg.loc['grid'].round(4).to_string())
tab=df.pivot(index=['condition','seed'],columns='model',values='all')
for name in ('core24','wide24','recent64','core20'):
    delta=(tab.pre24-tab[name]).groupby(level=0)
    d=delta.mean()
    h=delta.std()*t.ppf(.975,11)/np.sqrt(12)
    print('grid paired delta vs',name,d['grid'],h['grid'])
print(avg['acc'].unstack()[['core20','core24','pre24','recent64']].round(3).to_string())
