from pathlib import Path
import pandas as pd,numpy as np,zipfile,hashlib,requests
fields='state_fips bridge_id deck superstructure substructure culvert routine_insp_ym insp_interval_months year_built adt length_ft max_span_ft deck_width_ft spans_main aadt_truck lat lon material_class owner'.split()
names='g id D S B C date freq built adt length span width spans truck lat lon material owner'.split()
comp=list('DSBC')
f=Path('bridgespan_panel_2016_2026_csv.zip')
if not f.exists():
 r=requests.get('https://zenodo.org/records/24915907/files/'+f.name+'?download=1',timeout=600)
 r.raise_for_status()
 f.write_bytes(r.content)
assert hashlib.md5(f.read_bytes()).hexdigest()=='2e8ca96c7368dd3c3b7168f2487cfa7e'
digest=hashlib.sha256(f.read_bytes()).hexdigest()
z=zipfile.ZipFile(f)
def read(y):
 h=next(k for k in z.namelist() if str(y) in Path(k).name and k.endswith('.csv'))
 x=pd.read_csv(z.open(h),dtype=str,usecols=fields,keep_default_na=False)[fields]
 x.columns=names
 x.id=x.id.str.strip()
 x.g=pd.to_numeric(x.g)
 n=len(x);x=x.loc[(x.id!='')&~x.duplicated(['g','id'],keep=False)].copy()
 for c in comp:x[c+'N']=x[c].str.strip().eq('N').astype(int)
 for c in names[2:-2]:x[c]=pd.to_numeric(x[c],errors='coerce')
 for c in comp:x[c]=x[c].where(x[c].between(0,9))
 x['r']=x[comp].min(axis=1)
 m=x.date%100;yr=x.date//100
 x['t']=(yr*12+m).where(m.between(1,12)&yr.between(1900,y))
 print(y,n,len(x),x.t.notna().sum(),x.r.notna().sum(),flush=True)
 with open('manifest.csv','a') as out:print(y,n,len(x),digest,sep=',',file=out)
 return x
Path('manifest.csv').write_text('year,records,unique_keys,sha256\n')
a=read(2019)
for y in range(2020,2026):
 b=read(y)
 d=a.merge(b[['g','id','t','r']+comp],on=['g','id'],suffixes=('','2'),validate='1:1')
 d['gap']=d.t2-d.t
 d['status']=np.select([d.gap.isna(),d.gap<0,d.gap==0,d.r.isna()|d.r2.isna()],['invalid','reverse','same','unrated'],'later')
 d['year']=y-1
 d['age']=d.year-d.built
 d['lag']=12*d.year+12-d.t
 d['event']=(d.r>=5)&(d.r2<=4)
 print(d.status.value_counts().to_dict(),d.event[d.status=='later'].sum(),flush=True)
 d.to_pickle(f'{y}.pkl')
 a=b
