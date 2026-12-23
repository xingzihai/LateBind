import pandas as pd,sys
df=pd.read_csv(sys.argv[1])
for key in sys.argv[2:]:
 print(df.pivot_table(index=['kind','initial'] if 'condition' not in df else ['condition'],columns='model',values=key).round(3).to_string())
