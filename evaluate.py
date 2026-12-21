import pandas as pd,numpy as np,json
from pathlib import Path
from sklearn.metrics import average_precision_score as ap,roc_auc_score as auc,precision_recall_curve
from scipy.stats import binomtest,norm
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
threadpool_limits(6)
def ci(k,n):
 if n==0:return [None,None]
 return list(binomtest(int(k),int(n)).proportion_ci(method='wilson'))
def ratio(k,n):return k/n if n else None
def totals(t):
 n=len(t);e=int(t.event.sum());return [n,e,*ci(e,n)]
def tally(t,h):
 n,e,*_=totals(t);k=len(h);v=int(h.event.sum());a,b=ci(v,k);c,d=ci(v,e)
 return [n,e,k,v,ratio(v,k),a,b,ratio(v,e),c,d,ratio(v*n,k*e),ratio(k,v),ratio(a*n,e) if k else None,ratio(b*n,e) if k else None,ratio(1,b),ratio(1,a) if a and a>1e-12 else None]
def rank(t,key):
 return t.sort_values([key,'tie'],ascending=[False,True])
def stats(t,key):
 y=t.r2<=4;p=t[key];u=t[t.r>=5]
 return [len(t),int(y.sum()),abs(t.r2-t[key+'hat']).mean(),auc(y,p),ap(y,p),((p-y.astype(float))**2).mean(),ap(u.event,u[key]),int(u.event.sum())]
def coverage(t,key):
 l=t[key+'lo'];h=t[key+'hi']
 cv=t.r2.between(l,h);s=h-l+1
 a=cv.groupby(t.g).agg(['size','mean']);a['width']=s.groupby(t.g).mean()
 j=a[a['size']>=500]
 return [cv.mean(),s.mean(),int(j['mean'].idxmin()),j['mean'].min(),int((j['mean']<.90).sum()),len(j)],a
def order(t):
 t=t.copy()
 t['tie']=np.random.default_rng(711).permutation(len(t))
 t['Rating']=-t.r
 t['Cross']=(t.DROlo<=4)&(t.DROhi>4)
 t['Shift']=(t.DRO+.1*t.Cross).clip(upper=1)
 return t
def reserve(t,k):
 a=t.iloc[:k-k//5]
 b=t.iloc[len(a):].sort_values(['Cross','DROhi','DRO','tie'],ascending=[False,False,False,True]).iloc[:k//5]
 return pd.concat([a,b])
def compare(t):
 z=rank(t,'DRO');res={}
 for k in [1000,2500,5000,10000]:
  a=z[:k]
  for key in ['DRO','Rating','Schedule','Logit','ERM','Boost','Shift','Reserve','Forest']:
   b=reserve(z,k) if key=='Reserve' else rank(t,key)[:k]
   res[str(k)+key]=tally(t,b)+[k-len(b.index.intersection(a.index))]
 return res
R={};sub=[];rel=[];miss=[];flow=[];sel=[];gaps=[];ab=[]
methods='Persist Markov Linear Forest Boost ERM DRO Physical NMF Stable'.split()
for y in range(2020,2026):
 t=pd.read_pickle(f'{y}.pkl')
 a=t[t.status=='later']
 flow.append([y,len(t),*[int((t.status==i).sum()) for i in ['invalid','reverse','same','unrated','later']],(a.r==a.r2).sum(),a.event.sum(),*a.gap.quantile([0,.25,.5,.75,1]).tolist(),(a.r-a.r2).abs().mean()])
 gaps.append(a.gap.value_counts().rename(y))
 for g,b in [('all',t),*t.groupby('g')]:
  for s,z in b.groupby(b.status=='later'):
   sel.append([y,g,s,len(z),z.r.mean(),(z.r<=4).mean(),z.age.median(),z.adt.median(),z.freq.median(),z.C.notna().mean()])
  for c in 'D S B C freq age adt length span width spans truck lat lon lag material owner'.split():
   na=b[c+'N'].sum() if c in list('DSBC') else 0
   miss.append([y,g,c,len(b),na,(b[c].isna()|b[c].eq('')).sum()-na])
 if y<2023:continue
 b=order(pd.read_pickle(f'{y}pred.pkl'))
 assert len(b)==len(a)
 b[['Stable','Stablehat']]=pd.read_pickle(str(y)+'stable.pkl').to_numpy()
 u=b[b.r>=5];z=rank(u,'DRO')
 rec={'models':{k:stats(b,k) for k in methods},'budget':compare(u),'cov':{},'gap':{},'groups':{},'ap':{k:ap(u.event,u[k]) for k in ['Logit','Schedule','Rating']}}
 b['Pointlo']=b['Pointhi']=b.r
 for key in ['Point','Persist','ERM','DRO','DROLocal','Boost']:
  rec['cov'][key],q=coverage(b,key)
  rel.extend([[y,key,g,*r] for g,r in q.iterrows()])
 for label,i in [('short',b.gap<12),('normal',b.gap.between(12,24)),('long',b.gap>24),('fixed',b.gap==24)]:
  v=b[i]
  if len(v):rec['gap'][label]=stats(v,'DRO')
 for typ,groups in [('rating',u.groupby('r')),('state',u.groupby('g'))]:
  for g,v in groups:
   for k in [1000,2500,5000,10000]:
    h=z[:k];h=h[h.index.isin(v.index)]
    sub.append([y,typ,g,k,*tally(v,h),*totals(v)[2:]])
    if k==5000 and typ=='rating':rec['groups'][str(int(g))]=tally(v,h)
 e=u[u.event];drivers=e[['D2','S2','B2','C2']].le(4)
 label=drivers.idxmax(axis=1).mask(drivers.sum(axis=1)>1,'Multiple')
 rec['driver']={k:[len(v),len(v.index.intersection(z[:5000].index)),*ci(len(v.index.intersection(z[:5000].index)),len(v))] for k,v in e.groupby(label)}
 R[y]=rec
 print(y,rec['models']['DRO'],flush=True)
pd.DataFrame(flow,columns='year matched invalid reverse same unrated later unchanged events min q1 median q3 max mae'.split()).to_csv('flow.csv',index=False)
pd.concat(gaps,axis=1).fillna(0).sort_index().to_csv('months.csv')
pd.DataFrame(sub,columns='year type group budget eligible events selected hits precision pLow pHigh recall rLow rHigh lift NNI liftLow liftHigh NNILow NNIHigh rateLow rateHigh'.split()).to_csv('strata.csv',index=False)
pd.DataFrame(rel,columns='year method state n coverage width'.split()).to_csv('coverage.csv',index=False)
pd.DataFrame(miss,columns='year state field n Ncode missing'.split()).to_csv('missing.csv',index=False)
pd.DataFrame(sel,columns='year state included n rating poor age traffic schedule culvert'.split()).to_csv('selection.csv',index=False)
# Fixed-list paired comparisons among event bridges in the final year.
tests=[]
for k in [1000,2500,5000,10000]:
 for key in ['Rating','Logit','ERM','Reserve']:
  h=z[:k];j=reserve(z,k) if key=='Reserve' else rank(u,key)[:k]
  i1=h.index[h.event];i2=j.index[j.event]
  l=len(i1.difference(i2));r=len(i2.difference(i1))
  tests.append([k,key,l,r,binomtest(l,l+r).pvalue if l+r else 1])
tests.sort(key=lambda x:x[-1])
p=0
for j,row in enumerate(tests):
 p=max(p,min(1,(len(tests)-j)*row[-1]));row.append(p)
pd.DataFrame(tests,columns='budget comparator onlyDRO onlyComparator raw Holm'.split()).to_csv('tests.csv',index=False)
R['tests']=tests
v=pd.read_pickle('2025outpred.pkl')
R['transfer']={str(g):stats(t,'DRO') for g,t in v.groupby('g')}
# Propensity sensitivity conditional on observable origin fields
a=t=pd.read_pickle('2025.pkl')
X=pd.get_dummies(a[['r','age','adt','freq','lag','length','g','CN']],columns=['g']).astype(float)
from sklearn.model_selection import KFold
inc=(a.status=='later').values;prop=np.empty(len(a))
for i,j in KFold(5,shuffle=True,random_state=73).split(a):
 prop[j]=HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=15,random_state=73).fit(X.iloc[i],inc[i]).predict_proba(X.iloc[j])[:,1]
assert np.array_equal(a.id.values[inc],b.id.values)
w=1/np.maximum(.05,prop[inc]);i=b.r>=5
R['weights']=[np.mean(prop[inc]<.05),w.sum()**2/(w@w),np.average(abs(b.r2-b.DROhat),weights=w),np.average(b.event[i],weights=w[i]),ap(b.event[i],b.DRO[i],sample_weight=w[i]),np.average(b.r2.between(b.DROlo,b.DROhi),weights=w)]
R['curves']={}
for key in ['DRO','Logit','Boost','ERM','Rating']:
 p,r,_=precision_recall_curve(u.event,u[key])
 j=np.unique(np.linspace(0,len(p)-1,400,dtype=int))
 R['curves'][key]=np.c_[r[j],p[j]].round(6).tolist()
R['cal']=[]
for _,v in u.groupby(pd.qcut(u.DRO,10,duplicates='drop'),observed=True):
 R['cal'].append([len(v),v.DRO.mean(),v.event.mean(),*ci(v.event.sum(),len(v))])
R['flow']=flow
R['sources']=[len(u),int(u.event.sum()),int(u.Cross.sum()),int((u.r==5).sum()),int((u.r==5).loc[u.event].sum())]
R['extra']={str(y):pd.read_csv(str(y)+'selection.csv').query('keep').field.tolist() for y in range(2023,2026)}
R['trans']=pd.crosstab(b.r,b.r2).reindex(index=range(10),columns=range(10),fill_value=0).values.tolist()
R['intervals']={str(k):[int(v.min()),int(v.max())] for k,v in pd.DataFrame(rel,columns='year method state n coverage width'.split()).query("year==2025 and method=='Point'").groupby('method').n}
R['distro']=pd.crosstab(a.g,a.status=='later',normalize='columns').to_dict()
R['schedule']=a.freq.value_counts().head().to_dict()
R['jurmiss']={c:[float(v.min()),float(v.max())] for c,v in a[list('DSBC')+['truck','freq','adt','age']].isna().groupby(a.g).mean().items()}
# Repeated bridges contribute one summed contrast per cluster.
pooled=[]
for y in [2023,2024,2025]:
 t=pd.read_pickle(str(y)+'pred.pkl')
 v=t[['g','id']].copy()
 for k in ['DRO','ERM','Boost','Persist']:
  v[k]=(t.r2-t[k+'hat']).abs()
 pooled.append(v)
f=pd.concat(pooled)
h=f.groupby(['g','id']).agg({'DRO':['sum','size'],'Boost':'sum','ERM':'sum','Persist':'sum'}).values
rng=np.random.default_rng(742)
# Sparse event counts do not enter this MAE resampling calculation.
delta=h[:,0,None]-h[:,2:];n=h[:,1]
boot=[]
for j in range(1000):
 ii=rng.integers(0,len(n),size=len(n))
 boot.append(delta[ii].sum(axis=0)/n[ii].sum())
R['paired']=[len(h),*(np.vstack([delta.sum(0)/n.sum(),np.quantile(boot,[.025,.975],axis=0)]).T.tolist())]

R['selection']=[r for r in sel if r[1]=='all']
R['tail']=[r for r in rel if r[0]==2025 and r[1]=='DRO' and r[3]>=500]
R['months']=a.gap[a.status=='later'].value_counts().to_dict()
R['miss']=[r for r in miss if r[0]==2025 and r[1]=='all']
def encode(x):return x.item()
Path('results.json').write_text(json.dumps(R,default=encode,allow_nan=False))

