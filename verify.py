from pathlib import Path
import pandas as pd,numpy as np,json
from sklearn.metrics import average_precision_score
from scipy.stats import hypergeom,binomtest
from statsmodels.stats.multitest import multipletests
R=json.loads(Path('results.json').read_text())
tests=pd.read_csv('tests.csv')
assert np.allclose(multipletests(tests.raw,method='holm')[1],tests.Holm)
for y in ('2023','2024','2025'):
 t=pd.read_pickle(y+'pred.pkl')
 assert not t.duplicated(['g','id']).any()
 assert np.isclose(abs(t.r2-t.r).mean(),R[y]['models']['Persist'][2])
 t['tie']=np.random.default_rng(711).permutation(len(t))
 t=t[t.r>=5]
 h=t.sort_values(['DRO','tie'],ascending=[False,True]).head(5000)
 q=t[t.r==5]
 print(y,len(q),q.event.sum(),hypergeom.interval(.95,len(q),q.event.sum(),5000),len(h[h.r==5]),h.event.sum(),flush=True)
 assert h.event.sum()==R[y]['budget']['5000DRO'][3]
 assert t.event.sum()==sum(k[0] for k in R[y]['driver'].values())
 if y=='2025':
  for g in [6,36,48]:
   a=t[t.g==g];print(g,len(a),average_precision_score(a.event,a.DRO))
  for k in ['DRO','ERM','Logit','Rating']:
   z=t.assign(Rating=-t.r).sort_values([k,'tie'],ascending=[False,True]).head(5000)
   print(k,len(z[z.r==5]),z.event.sum(),(z.DROlo<=4).sum(),z.Cross.sum() if 'Cross' in z else ((z.DROlo<=4)&(z.DROhi>4)).sum())
  for name,o in t.groupby('r'):print(name,len(o),o.event.sum())
  print('states',h.g.nunique(),h[h.event].g.nunique())
print('passed')