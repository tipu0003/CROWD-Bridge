import pandas as pd,numpy as np,json
from sklearn.metrics import average_precision_score as ap
r={}
for y in range(2023,2026):
 t=pd.read_pickle(str(y)+'pred.pkl')
 u=t[t.gap<=60];w=u[u.r>=5]
 r[y]=[len(t)-len(u),int(t[t.gap>60].event.sum()),abs(u.r2-u.DROhat).mean(),ap(w.event,w.DRO)]
 if y==2025:
  a=t[t.r>=5].copy();a['tie']=np.random.default_rng(711).permutation(len(t))[t.r.values>=5]
  h=a.sort_values(['DRO','tie'],ascending=[False,True])[:5000]
  for k in ['g','r']:
   print(h.groupby(k).event.agg(['size','sum']).sort_values('sum',ascending=False).head(6))
  print('excluded event extremes',h.loc[h.gap>60].event.sum(),t.loc[t.gap>600,['g','date','gap']].head(5))
print(r)
json.dump(r,open('sensitivity.json','w'))