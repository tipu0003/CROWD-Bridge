"""Validate the held-out predictions and report endpoint attribution and subgroup uncertainty."""
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score
import json
R=json.loads(Path("results.json").read_text())
C=list('DSBC')
rows=[];byyear=[];bygeo=[]
for y in range(2020,2026):
 a=pd.read_pickle(f'{y}.pkl')
 for c in ['material','owner']:
  print(y,c,a[c].value_counts().head(3).to_dict(),a[c].eq('').sum())
 if y<2023:continue
 d=pd.read_pickle(f'{y}pred.pkl')
 assert d[['g','id','r','r2']].reset_index(drop=True).equals(a.loc[a.status=='later',['g','id','r','r2']].reset_index(drop=True))
 d['tie']=np.random.default_rng(711).permutation(len(d))
 u=d[d.r>=5].copy()
 h=u.sort_values(['DRO','tie'],ascending=[False,True]).head(5000)
 ev=u[u.event]
 flags=ev[[c+'2' for c in C]].le(4).to_numpy()
 no_base=ev[C].isna().to_numpy()
 any_missing=(no_base & flags).any(axis=1)
 only_missing=~((~no_base)&flags).any(axis=1)
 assert np.all(flags.any(axis=1))
 print(y,'any/only',any_missing.sum(),only_missing.sum(),'hits',ev.index[any_missing].isin(h.index).sum())
 print('freq missing:',a.freq.isna().sum(),'width range:',a.width.isna().groupby(a.g).mean().agg(['min','max']).tolist())
 for label,v in [('all',ev),('no_baseline_for_any_poor_component',ev[only_missing]),('at_least_one_poor_component_without_baseline',ev[any_missing])]:
  rows.append([y,label,len(v),v.index.isin(h.index).sum()])
 for key,n,m in [('incidence',len(ev),len(u)),('precision',h.event.sum(),5000),('recall',h.event.sum(),len(ev))]:
  byyear.append([y,key,n,m,n/m,*binomtest(int(n),m).proportion_ci(method='wilson')])
 for g in [6,36,48]:
  t=u[u.g==g]
  bygeo.append([y,g,len(t),t.event.sum(),average_precision_score(t.event,t.DRO)])
 for code,cases in ev.groupby(np.where(flags.sum(axis=1)>1,'Multiple',np.array(['D2','S2','B2','C2'])[flags.argmax(axis=1)])):
  assert [len(cases),cases.index.isin(h.index).sum()]==R[str(y)]['driver'][code][:2]
 for key,idx in [('short',d.gap<12),('normal',d.gap.between(12,24)),('long',d.gap>24),('fixed',d.gap==24)]:
  t=d[idx];v=t[t.r>=5]
  j=R[str(y)]['gap'][key]
  assert np.allclose([len(t),abs(t.r2-t.DROhat).mean(),average_precision_score(t.r2<=4,t.DRO),average_precision_score(v.event,v.DRO),v.event.sum()],[j[k] for k in [0,2,4,6,7]])
 if y==2025:
  print('cross by capacity',[(n,u.nlargest(n,'DRO').DROlo.le(4).sum()) for n in [1000,2500,4000,5000,10000]])
  print('upper',u.DROhi.value_counts().to_dict())
  print('N codes',a[C].isna().sum().to_dict())
  print('achieved',u.event.mean(),h.event.sum(),ev.groupby('g').size().nlargest(3).to_dict())
  t=pd.read_pickle('2025outpred.pkl')
  assert set(t.g)=={6,36,48}
  for g,v in t.groupby('g'):
   j=R['transfer'][str(g)];w=v[v.r>=5]
   assert np.allclose([len(v),abs(v.r2-v.DROhat).mean(),average_precision_score(v.r2<=4,v.DRO),average_precision_score(w.event,w.DRO),w.event.sum()],[j[k] for k in [0,2,4,6,7]])
pd.DataFrame(rows,columns=['year','definition','events','captures5000']).to_csv('component_audit.csv',index=False)
pd.DataFrame(byyear,columns=['year','measure','numerator','denominator','rate','low','high']).to_csv('annual_rates.csv',index=False)
pd.DataFrame(bygeo,columns=['year','state','eligible','events','event_AP_with_history']).to_csv('state_history.csv',index=False)
print('verified')
