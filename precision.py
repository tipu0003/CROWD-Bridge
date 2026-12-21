import pandas as pd,numpy as np
from sklearn.metrics import precision_recall_curve,average_precision_score
t=pd.read_pickle('2025pred.pkl')
t=t[t.r>=5].copy()
t['Rating']=-t.r
out=[]
for key in ['DRO','Logit','Boost','Rating']:
 p,r,thresholds=precision_recall_curve(t.event,t[key])
 i=np.unique(np.r_[0,np.flatnonzero(np.diff(r)<0),len(r)-1])
 assert r[0]==1 and np.isclose(p[0],t.event.mean())
 assert np.isclose(-np.dot(np.diff(r[i]),p[i[:-1]]),average_precision_score(t.event,t[key]))
 out.append(pd.DataFrame(dict(model=key,recall=r[i],precision=p[i])))
pd.concat(out).to_csv('pr.csv',index=False)
print(len(out[0]),flush=True)

