import os,time,platform
os.environ['OMP_NUM_THREADS']='8'
os.environ['OPENBLAS_NUM_THREADS']='4'
os.environ['MKL_NUM_THREADS']='4'
import pandas as pd,numpy as np,torch,sklearn
from torch import nn
from sklearn.ensemble import RandomForestClassifier,HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import NMF
from pathlib import Path
import sys
torch.set_num_threads(6)
dev='cuda' if torch.cuda.is_available() else 'cpu'
print(platform.python_version(),sklearn.__version__,torch.__version__,torch.cuda.get_device_name() if dev=='cuda' else dev,flush=True)
def train(x,y,g,X,mode):
 torch.manual_seed(71)
 net=nn.Linear(x.shape[1],2) if mode=='Linear' else nn.Sequential(nn.Linear(x.shape[1],64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,2))
 net.to(dev)
 opt=torch.optim.AdamW(net.parameters(),lr=.004)
 def tensor(a):return torch.as_tensor(a,device=dev,dtype=torch.float32)
 x=tensor(x);y=tensor(y);X=tensor(X)
 groups,g=np.unique(g,return_inverse=True);g=tensor(g).long()
 q=torch.zeros(len(groups),device=dev)
 cuts=tensor(np.arange(9)+.5)
 def prob(x):
  offset,s=net(x).unbind(1)
  c=torch.sigmoid((cuts[None,:]-x[:,0,None]-offset[:,None])/(.08+.35*torch.sigmoid(s[:,None])))
  return torch.diff(nn.functional.pad(c,(1,1),value=0)+tensor_end,dim=1)
 tensor_end=tensor([0]*10+[1])
 for epoch in range(16):
  for i in torch.randperm(len(x),device=dev).split(8192):
   loss=-prob(x[i]).gather(1,y[i,None].long()).clamp_min(1e-7).log().flatten()
   if mode=='DRO':
    h=g[i];v=torch.zeros_like(q).scatter_add_(0,h,loss)
    count=torch.zeros_like(q).scatter_add_(0,h,torch.ones_like(loss))
    avg=v/count.clamp_min(1)
    q+=.003*avg.detach()
    loss=(q.softmax(0)*avg).sum()
   opt.zero_grad();loss.mean().backward();opt.step()
 print(mode,x.shape[1],sum(p.numel() for p in net.parameters()),flush=True)
 with torch.no_grad():return torch.cat([prob(j) for j in X.split(32768)]).cpu().numpy()
def fit(year,hold):
 start=time.time()
 def read(i):
  a=pd.read_pickle(f'{i}.pkl')
  return a[a.status=='later'].copy()
 tr=pd.concat([read(i) for i in range(2020,year-1)],ignore_index=True)
 ca=read(year-1);te=read(year)
 if hold:
  tr=tr[~tr.g.isin([6,48,36])];ca=ca[~ca.g.isin([6,48,36])];te=te[te.g.isin([6,48,36])]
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
 tag=str(year)+('out' if hold else '')
 Path(tag+'.txt').write_text('\n'.join(map(str,x.columns)))
 x=x.to_numpy(dtype='float32');y=tr.r2.to_numpy(int);g=tr.g.values
 t=a.iloc[n:].reset_index(drop=True);r=t.r.to_numpy(int)
 pred={}
 for mode in (['DRO'] if hold else ['DRO','ERM','Linear','Physical']):
  z=base if mode=='Physical' else x
  pred[mode]=train(z[:n],y,g,z[n:],mode)
 if not hold:
  pred['Persist']=np.eye(10)[r]
  w=np.zeros((10,10));np.add.at(w,(tr.r.to_numpy(int),y),1)
  pred['Markov']=((w+.5)/(w.sum(1)[:,None]+5))[r]
  for label,z in [('Logit',x),('Schedule',simple)]:
   ok=tr.r.values>=5
   model=LogisticRegression(max_iter=500,tol=1e-7).fit(z[:n][ok],y[ok]<=4)
   t[label]=model.predict_proba(z[n:])[:,1]
  nm=NMF(n_components=6,init='random',random_state=71,max_iter=100,tol=.005)
  u=np.maximum(base[:,1:]+5,0).astype('float32')
  nm.fit(u[:n:20]);z=np.column_stack([a.r,nm.transform(u)])
  pred['NMF']=train(z[:n],y,g,z[n:],'NMF')
  rf=RandomForestClassifier(n_estimators=64,min_samples_leaf=40,max_features='sqrt',n_jobs=12,random_state=71).fit(x[:n],y)
  p=np.zeros((len(r),10));p[:,rf.classes_]=rf.predict_proba(x[n:]);pred['Forest']=p
  print('Forest',time.time()-start,flush=True)
  # Fit a binary probability at each ordinal cut.
  vals=[]
  for j in range(9):
   target=y<=j
   if target.min()==target.max():v=np.full(len(r),target.mean())
   else:
    model=HistGradientBoostingClassifier(max_iter=65,max_leaf_nodes=15,learning_rate=.08,l2_regularization=2,early_stopping=False,random_state=71).fit(base[:n],target)
    v=model.predict_proba(base[n:])[:,1]
   vals.append(v)
  pred['Boost']=np.diff(np.c_[np.zeros(len(r)),np.sort(np.array(vals).T,axis=1),np.ones(len(r))],axis=1)
 for key,p in pred.items():
  assert np.isfinite(p).all() and np.allclose(p.sum(1),1,atol=1e-5)
  t[key]=p[:,:5].sum(1);t[key+'hat']=(p.cumsum(1)<.5).sum(1)
  score=1-p[np.arange(len(t)),t.r2.to_numpy(int)]
  def quant(s):return np.sort(s)[min(len(s)-1,int(np.ceil(.9*(len(s)+1)))-1)]
  for suffix in (['','Local'] if key=='DRO' else ['']):
   q=quant(score[:m])
   if suffix:q=t.g.map(pd.Series(score[:m]).groupby(t.g[:m]).agg(quant)).fillna(q).values[:,None]
   mask=(1-p<=q);mask[np.arange(len(t)),p.argmax(1)]=True
   t[key+suffix+'lo']=mask.argmax(1);t[key+suffix+'hi']=9-mask[:,::-1].argmax(1)
 t.iloc[m:].copy().to_pickle(tag+'pred.pkl')
 print(tag,n,m,len(te),time.time()-start,flush=True)
for arg in sys.argv[1:]:fit(int(arg[:4]),arg.endswith('out'))
