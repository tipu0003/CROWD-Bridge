from fit import *
from sklearn.feature_selection import f_classif
from sklearn.metrics import average_precision_score
for year in [2023,2024,2025]:
 def read(i):
  a=pd.read_pickle(f'{i}.pkl')
  return a[a.status=='later'].copy()
 tr=pd.concat([read(i) for i in range(2020,year-1)],ignore_index=True)
 ca=read(year-1);te=read(year)
 n=len(tr);m=len(ca)
 a=pd.concat([tr,ca,te],ignore_index=True)
 cols='D S B C DN SN BN CN freq age adt length span width spans truck lat lon lag'.split()
 a.adt=np.log1p(a.adt.clip(lower=0))
 x=a[cols].astype(float)
 miss=x.isna().astype(float)
 x=x.fillna(x.iloc[:n].median()).fillna(0)
 x=((x-x.iloc[:n].mean())/x.iloc[:n].std().replace(0,1)).clip(-5,5)
 x=pd.concat([a.r,x,miss.add_suffix('_missing')],axis=1)
 simple=x[['r','freq','freq_missing']].values
 base=x.drop(columns=['lat','lon','lat_missing','lon_missing']).values
 for c in ['g','material','owner']:
  x=pd.concat([x,pd.get_dummies(a[c]).reindex(columns=sorted(a[c].iloc[:n].dropna().unique()),fill_value=0).add_prefix(c+'_')],axis=1)
 import warnings
 rng=np.random.default_rng(73)
 cnt=np.zeros(x.shape[1])
 ok=np.flatnonzero(tr.r.to_numpy()>=5)
 for j in range(30):
  i=rng.choice(ok,30000,replace=False)
  with warnings.catch_warnings():
   warnings.simplefilter('ignore')
   val=f_classif(x.iloc[i].to_numpy(dtype='float32'),a.event.iloc[i])[0]
  cnt[np.argsort(-np.nan_to_num(val))[:25]]+=1
 keep=cnt>=18;keep[0]=True
 pd.DataFrame(dict(field=x.columns,count=cnt,keep=keep)).to_csv(str(year)+'selection.csv',index=False)
 print(year,list(x.columns[keep]),flush=True)
 z=x.loc[:,keep].to_numpy(dtype='float32')
 y=tr.r2.to_numpy(int);g=tr.g.values
 p=train(z[:n],y,g,z[n:],'DRO')[m:]
 te['Stable']=p[:,:5].sum(1);te['Stablehat']=(p.cumsum(1)<.5).sum(1)
 te[['Stable','Stablehat']].reset_index(drop=True).to_pickle(str(year)+'stable.pkl')
