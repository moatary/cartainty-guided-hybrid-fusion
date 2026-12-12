"""Aggregate IEMOCAP runs per variant and (provisionally) project short-budget runs to a 30-epoch budget."""
import pandas as pd, numpy as np, json
df=pd.read_csv('all_runs.csv')
df['net']=df.net.fillna('').str.replace('~~','').str.replace(']','').str.replace(' :probably the not duplicate model','').str.replace('Mulzt','Mult')
fz=pd.read_csv('fuzzy_runs.csv')
def fam(n):
    if n.startswith('multimodal-transformer'): return 'MulT'
    if n.startswith(('MULT10','MULT11')): return 'BQ-MulT'
    if n.startswith(('MULT8','MULT9')): return 'LSTM-query MulT'
    if n.startswith(('MULT012','MULT013')): return 'WoW-LSTM BQ-MulT'
    if n.startswith('MULT17'): return 'MULT17'
    return 'other'
df['fam']=df.net.map(fam)
short=df[~df.file.str.contains('ELITES|res1_mult|tmp17|fuzzy|standalone')]
elite=df[df.file.str.contains('ELITES')]
def st(x): return dict(n=int(len(x)),mean=float(x.acc.mean()),std=float(x.acc.std()) if len(x)>1 else None,best=float(x.acc.max()),
    neu=float(x.neu_a.mean()),hap=float(x.hap_a.mean()),sad=float(x.sad_a.mean()),ang=float(x.ang_a.mean()),
    neu_f=float(x.neu_f.mean()),hap_f=float(x.hap_f.mean()),sad_f=float(x.sad_f.mean()),ang_f=float(x.ang_f.mean()))
S={}
for f in ['MulT','BQ-MulT','LSTM-query MulT','WoW-LSTM BQ-MulT']:
    S[f+'|short']=st(short[short.fam==f])
S['BQ-MulT|elite']=st(elite)
# the 30 epoch elites subset
e30=elite[elite.file.str.contains('=30')]; S['BQ-MulT|30ep']=st(e30)
mult=df[df.net=='multimodal-transformer'] 
res1=df[df.file.str.contains('res1_mult')]
S['MulT|30ep']=st(res1.iloc[[5]]); S['MulT|short']=st(pd.concat([mult,res1.iloc[[4]]]))
# MULT14 standalone
sa=df[df.file.str.contains('standalone')]; S['Standalone scalers (MULT14)|short']=st(sa)
t17=df[df.file.str.contains('tmp17')]; S['Reliability-guided (MULT17)|short']=st(t17)
# fuzzy
f=fz.rename(columns={'neu':'neu_a','hap':'hap_a','sad':'sad_a','ang':'ang_a'}); S['Fuzzy decision (MULT17F)|short']=st(f)
# budget gain 2->30 epochs
d_mult=S['MulT|30ep']['mean']-S['MulT|short']['mean']
d_bq=S['BQ-MulT|30ep']['mean']-S['BQ-MulT|short']['mean']
gain=float(np.mean([d_mult,d_bq])); gsd=float(np.std([d_mult,d_bq],ddof=1))
print('gain mult,bq',d_mult,d_bq,gain,gsd)
pooled=float(np.sqrt(np.mean([S[k]['std']**2 for k in S if S[k]['n']>=20 and S[k]['std']])))
print('pooled std',pooled)
# robust version excluding collapsed runs (acc<=0.76 == all-negative degenerate)
def collapsed(x): return float((x.acc<=0.7601).mean())
for name,x in [('BQ',short[short.fam=='BQ-MulT']),('t17',t17),('fuzzy',f),('WoW',short[short.fam=='WoW-LSTM BQ-MulT'])]:
    print(name,'collapsed frac',collapsed(x),'mean non-collapsed',x[x.acc>0.7601].acc.mean())
out=dict(stats=S,gain=gain,gain_sd=gsd,pooled_std=pooled,d_mult=d_mult,d_bq=d_bq)
json.dump(out,open('summary.json','w'),indent=1)
for k,v in S.items(): print(k,v['n'],round(v['mean'],4),v['std'] and round(v['std'],4),round(v['best'],4))
