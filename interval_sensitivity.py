import pandas as pd, numpy as np, json
from pathlib import Path
from scipy.stats import binomtest
out=[]
for year in (2023,2024,2025):
 d=pd.read_pickle(f'{year}pred.pkl')
 d['tie']=np.random.default_rng(711).permutation(len(d))
 d['width']=d.DROhi-d.DROlo+1
 u=d[d.r>=5].sort_values(['DRO','tie'],ascending=[False,True])
 for k in (1000,2500,5000,10000):
  m=4*k//5
  top=u.iloc[:k]
  rest=u.iloc[m:]
  for rule in ('width','cross_then_risk'):
   c=rest.assign(cross=(rest.DROlo<=4)&(rest.DROhi>4))
   chosen=c.sort_values(['width' if rule=='width' else 'cross','DRO','tie'],ascending=[False,False,True]).iloc[:k-m]
   sel=pd.concat([u.iloc[:m],chosen])
   value=sel.event.sum()
   out.append([year,k,rule,len(top.index.difference(sel.index)),value,value/k,value/u.event.sum(),*binomtest(int(value),k).proportion_ci(method='wilson')])
   assert len(sel.index.unique())==k
 print(year,'flagged',((u.DROlo<=4)&(u.DROhi>4)).sum(),'widths',u.width.value_counts().to_dict())
 print('lower',u[u.DROlo<=4].event.sum())
a=pd.DataFrame(out,columns='year K variant replacements hits precision recall precision_low precision_high'.split())
print(a.to_string(index=False))
a.to_csv('interval_sensitivity.csv',index=False)
