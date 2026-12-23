import pandas as pd
d=pd.read_csv('route2.csv')
assert len(d)==240
print(d.groupby(['kind','n','sd','threshold'])[['before','after','all','acc','edit']].mean().round(4).to_string())
