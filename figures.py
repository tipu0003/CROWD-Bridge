import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt,numpy as np,json
from matplotlib.patches import Rectangle,Polygon
from pathlib import Path
mpl.rcParams.update({'font.size':10.7,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#80909a','text.color':'#122f48','axes.labelcolor':'#122f48','xtick.color':'#294658','ytick.color':'#294658','legend.frameon':False})
navy,sea,red,gold,grey='#133b60','#007c77','#bb4833','#d58620','#688599'
def save(n):
 plt.savefig(n+'.pdf',bbox_inches='tight',pad_inches=.07);plt.close()
def canvas(h):
 f,a=plt.subplots(figsize=(6.5,h));a.set(xlim=(0,100),ylim=(0,h*15));a.axis('off');return a
def rect(x,y,w,h,c):
 a.add_patch(Rectangle((x,y),w,h,facecolor=c,edgecolor='white',lw=.6))
def label(x,y,s,c=navy,**kw):a.text(x,y,s,color=c,ha='center',va='center',**kw)
def arrow(x,y,u,v):
 a.annotate('',xy=(u,v),xytext=(x,y),arrowprops=dict(arrowstyle='->',color=grey,lw=1.6))
a=canvas(3.4)
for y,k,s,c in [(44,'01  Link','Match state and structure number',navy),(31,'02  Filter','Require a later month and two ratings',sea),(18,'03  Estimate','Fit on past pairs, calibrate separately',navy),(5,'04  Evaluate','Score ratings, sets and new poor cases',sea)]:
 rect(1,y-4.7,30,9.4,c);rect(31,y-4.7,68,9.4,'#e8f1f4')
 label(16,y,k,'white',weight='bold');label(65,y,s)
 if y>5:arrow(50,y-4.6,50,y-8.6)
save('framework')
a=canvas(2.25)
for x in (8,46,84):
 rect(x,3,7,15,grey);rect(x-3,2,13,3,navy);rect(x-2,17,11,2,navy)
rect(5,19,90,4,sea);rect(4,23,92,2.7,navy)
for x in range(7,95,5):rect(x,25.7,.6,2,grey)
a.plot([7,93],[27.7]*2,c=grey,lw=1)
label(24,31,'Deck (58)');arrow(24,29,24,24)
label(72,31,'Superstructure (59)');arrow(72,29,72,21)
label(27,10,'Substructure\n(60)');arrow(39,10,47,10)
label(69,11,'Culvert (62)\ninapplicable',red)
save('bridge')
a=canvas(2.2)
rect(3,2,94,23,'#e3d5b9');rect(3,25,94,2.5,navy)
for i in range(6,96,10):rect(i,26,5,.4,'white')
rect(28,2,44,17,sea)
for i in (31,51):
 rect(i,4,18,12,'#fafcfd');rect(i,4,18,3,'#76bed5')
label(50,30.6,'Road and approach fill');label(14,13,'Barrel\n(62)');arrow(20,13,30,13)
label(85,13,'Open\ncell');arrow(79,13,63,12)
save('culvert')
a=canvas(2.2)
for i,y in enumerate([2023,2024,2025]):
 k=23-i*8;label(8,k,'Test '+str(y))
 for j in range(6):
  if 2020+j>y:continue
  c=red if 2020+j==y else sea if 2020+j==y-1 else navy
  rect(17+j*13.7,k-3.5,13.6,7,c);label(23.8+j*13.7,k,str(j+2020),'white')
for x,c,s in [(23,navy,'Training'),(53,sea,'Calibration'),(84,red,'Testing')]:label(x,31,s,c,weight='bold')
save('folds')

R=json.loads(Path('results.json').read_text())
v=R['2025'];years=['2023','2024','2025']
def plot(h=3):
 f,a=plt.subplots(figsize=(6.2,h));a.grid(axis='y',color='#d7e2e8',lw=.65);a.set_axisbelow(True);return a
def line(x,y,name,c,m):
 a.plot(x,y,m+'-',c=c,label=name,lw=2,ms=6)
F=np.array(R['flow'])
a=plot(2.65)
a.bar(F[:,0],100*F[:,6]/F[:,1],color=sea,label='Eligible')
a.bar(F[:,0],100*F[:,4]/F[:,1],bottom=100*F[:,6]/F[:,1],color=navy,label='Same month')
a.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=2)
a.set(ylabel='Share of matches (%)',xlabel='Endpoint year',ylim=(0,100))
save('cohort')
a=plot()
g={int(float(k)):v for k,v in R['months'].items()}
x=np.arange(1,50);vals=[g.get(i,0) for i in x];vals[-1]=sum(y for i,y in g.items() if i>=49)
a.bar(x,np.array(vals)/1000,color=[red if k==24 else navy for k in x])
a.set(xticks=[1,6,12,18,24,30,36,42,49],xticklabels=[1,6,12,18,24,30,36,42,'49+'],xlabel='Months between recorded inspections',ylabel='Pairs (thousands)')
save('months')
a=plot(3.6);a.grid(False)
t=np.array(R['trans']);p=t/np.maximum(t.sum(1)[:,None],1)
im=a.imshow(np.sqrt(p),cmap='Blues',vmin=0,vmax=1)
for i,j in zip(*np.where(p>=.01)):
 label(j,i,str(round(100*p[i,j])),'white' if p[i,j]>.45 else navy,fontsize=9)
a.set(xticks=range(10),yticks=range(10),xlabel='Subsequent rating',ylabel='Current rating')
save('transition')
a=plot()
for k,c,m in zip(['DRO','ERM','Boost','Forest','Markov'],[navy,red,sea,gold,grey],'os^Dx'):
 line(years,[R[y]['models'][k][6] for y in years],k,c,m)
a.set(ylabel='New-poor average precision',xlabel='Endpoint year');a.legend(bbox_to_anchor=(1.01,1))
save('events')
a=plot()
for k,c in zip(['DRO','Logit','Boost','Rating'],[navy,red,sea,gold]):
 import pandas as pd; T=pd.read_csv('pr.csv');x,y=T.loc[T.model==k,['recall','precision']].values.T
 assert np.isclose(y[0],R['sources'][1]/R['sources'][0])
 a.step(x[:-1],y[:-1],where='post',label=k,color=c,lw=1.6)
 a.plot([x[-2],0],[y[-2],y[-2]],color=c,lw=1.6)
a.scatter(1,y[0],s=32,clip_on=False,zorder=8,color=navy)
a.annotate('All candidates (1.43%)',xy=(1,y[0]),xytext=(.51,.115),fontsize=9.7,arrowprops=dict(arrowstyle='->',color=grey))
a.set(xlim=(0,1),ylim=(0,.24),xlabel='Recall',ylabel='Precision');a.legend(ncol=2,loc='upper right')
save('precision')
a=plot()
n,x,y,l,h=np.array(R['cal']).T
mx=max(x.max(),h.max())*105
a.plot([0,mx],[0,mx],'--',c=grey,label='Perfect calibration')
a.errorbar(x*100,y*100,yerr=100*np.maximum([y-l,h-y],0),fmt='o',color=sea,capsize=3,label='Risk deciles')
a.legend();a.set(xlabel='Mean predicted event risk (%)',ylabel='Observed events (%)')
save('calibration')
a=plot()
for k,c,m in zip(['Point','ERM','DRO','DROLocal'],[grey,red,navy,sea],'os^D'):
 line(years,[R[y]['cov'][k][3]*100 for y in years],{'Point':'Singleton','DROLocal':'Local DRO'}.get(k,k),c,m)
a.axhline(90,ls='--',color=grey);a.set(ylabel='Minimum coverage (%)',xlabel='Endpoint year');a.legend(bbox_to_anchor=(1,1))
save('minimum')
a=plot()
for k,c,m in zip(['DRO','Rating','Logit','Reserve'],[navy,red,sea,gold],'os^D'):
 x=[1000,2500,5000,10000]
 line(x,[100*v['budget'][str(i)+k][7] for i in x],k,c,m)
a.legend();a.set(xlabel='Review capacity',ylabel='Event recall (%)',xticks=x)
save('capacity')
a=plot(2.8)
for k,c,m in zip(['DRO','ERM','Boost','Forest','Linear'],[navy,red,sea,gold,grey],'os^Dx'):
 line(years,[R[y]['models'][k][2] for y in years],k,c,m)
a.legend(bbox_to_anchor=(1.01,1));a.set(ylabel='Mean absolute error',xlabel='Endpoint year')
save('error')
a=plot()
v1=sorted(R['tail'],key=lambda x:x[4]);x=np.arange(len(v1))
a.scatter(x,[100*t[4] for t in v1],s=25,c=sea)
a.axhline(90,ls='--',c=red)
a.set(xticks=x[::5],xticklabels=[str(t[2]) for t in v1[::5]],xlabel='State code, ordered by empirical coverage',ylabel='Coverage (%)')
save('states')

