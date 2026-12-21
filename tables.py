import json,numpy as np
from pathlib import Path
R=json.loads(Path('results.json').read_text())
years=['2023','2024','2025']
v=R['2025']
def table(name,cap,head,rows):
 h=head.split('|')
 fmt='l'+'r'*(len(h)-1)
 body=''.join(' & '.join(map(str,row))+r' \\'+'\n' for row in rows)
 out=r'''\begin{table}[!htbp]
\caption{'''+cap+r'''}\label{'''+name+r'''}
\small\setlength{\tabcolsep}{3.7pt}
\begin{tabular}{@{}'''+fmt+r'''@{}}
\toprule
'''+ ' & '.join(h)+r'''\\
\midrule
'''+body+r'''\botrule
\end{tabular}
\end{table}
'''
 Path(name+'.tex').write_text(out)
def num(x):return f'{x:,}'
def p(x):return f'{100*x:.2f}'
def d(x):return f'{x:.4f}'
def interval(t):return f'{p(t[0])} ({p(t[1])}--{p(t[2])})' if t[0]!=None else '---'
table('coh','Matched pairs by endpoint file. No later pair lacked a numeric rating.','Year|Matched|Invalid|Reverse|Same|Later|Unchanged|Events',[[a[0],*map(num,[a[i] for i in [1,2,3,4,6,7,8]])] for a in R['flow']])
table('select',r'Origin characteristics by eligibility. Age, daily traffic and scheduled months are medians. Poor and culvert columns give percentages.','Year|Eligible|Mean $R$|Poor|Age|Traffic|Months|Culvert',[[a[0],'Yes' if a[2] else 'No',f'{a[4]:.2f}',p(a[5]),int(a[6]),num(int(a[7])),int(a[8]),p(a[9])] for a in R['selection'] if a[0]>=2023])
table('models','Performance in 2025. AUC, AP and Brier refer to all poor outcomes. Event AP excludes structures that already had poor ratings.','Model|MAE|AUC|AP|Brier|Event AP',[[{'Physical':'Reduced ERM','Linear':'Linear ordinal','Stable':'Screened DRO','Persist':'Persistence'}.get(k,k),*map(d,t[2:7])] for k,t in v['models'].items()]+[[k,'---','---','---','---',d(t)] for k,t in v['ap'].items()])
table('time','GroupDRO performance by inspection gap. The 24-month subset also contributes to the 12--24 month row.','Year|Months|Pairs|MAE|Poor AP|Events|Event AP',[[y,{'short':'$<12$','normal':'12--24','long':'$>24$','fixed':'24 only'}[k],num(t[0]),d(t[2]),d(t[4]),num(t[7]),d(t[6])] for y in years for k,t in R[y]['gap'].items()])
table('sets','Empirical coverage and mean set size. The last three columns give the lowest coverage, the corresponding state code and the number below 90\\% among jurisdictions with at least 500 pairs.','Year|Method|Coverage|Size|Minimum|Code|Below',[[y,{'Point':'Singleton','Persist':'Cal. persistence','DROLocal':'Local DRO'}.get(k,k),d(t[0]),f'{t[1]:.2f}',d(t[3]),t[2],f'{t[4]}/{t[5]}'] for y in years for k,t in R[y]['cov'].items()])
table('lists',r'New-poor screening in 2025. Precision and recall show percentages with 95\% Wilson intervals. NNI counts reviews per captured event.','Slots|Hits|Precision|Recall|Lift|NNI',[[num(k),t[3],interval(t[4:7]),interval(t[7:10]),f'{t[10]:.2f}',f'{t[11]:.2f}'] for k in (1000,2500,5000,10000) for t in [v['budget'][str(k)+'DRO']]])
import csv
with open('interval_sensitivity.csv') as fp:
 width={row['year']:row for row in csv.DictReader(fp) if row['variant']=='width' and row['K']=='5000'}
table('policy','Event captures at 5,000 reviews. The last three columns give 2025 precision and recall in percent and replacements relative to GroupDRO. Width uses interval size to fill the reserved places.','Rule|2023|2024|2025|Precision|Recall|Replaced',[[k,*[R[y]['budget']['5000'+k][3] for y in years],p(t[4]),p(t[7]),num(t[-1])] for k in ['Rating','Schedule','Logit','Forest','Boost','ERM','DRO','Shift','Reserve'] for t in [v['budget']['5000'+k]]]+[['Width',*[width[y]['hits'] for y in years],p(float(width['2025']['precision'])),p(float(width['2025']['recall'])),width['2025']['replacements']]])
def pv(x):return '$<0.0001$' if x<.0001 else d(x)
table('paired','Paired capture tests for 2025. The two counts refer to events unique to GroupDRO and to the comparator. Holm adjustment covers all 16 rows.','Slots|Comparator|DRO only|Other only|Raw $p$|Holm $p$',[[num(k),key,l,r,pv(a),pv(b)] for k,key,l,r,a,b in sorted(R['tests'])])
table('drivers',r'Components at or below 4 at follow-up. The last three columns give the 2025 event share, hits and recall with 95\% limits at 5,000 GroupDRO slots. Joint cases enter only the multiple row.','Component|2023|2024|2025|Share (\\%)|Hits|Recall (\\%)',[[{'D2':'Deck','S2':'Superstructure','B2':'Substructure','C2':'Culvert','Multiple':'Multiple'}[k],*[R[y]['driver'][k][0] for y in years],p(t[0]/R['sources'][1]),t[1],interval([t[1]/t[0],*t[2:]])] for k,t in v['driver'].items()])
table('held','Joint exclusion of three states from fitting and calibration. Each row evaluates the held-out state in 2025.','State|Pairs|Events|MAE|Poor AP|Event AP',[[{'6':'California','36':'New York','48':'Texas'}[k],num(t[0]),t[7],d(t[2]),d(t[4]),d(t[6])] for k,t in R['transfer'].items()])

