import pandas as pd, numpy as np, json
df=pd.read_csv('all_runs.csv'); S=json.load(open('summary.json'))
df['net']=df.net.fillna('').str.replace('~~','').str.replace(']','')
t17=df[df.file.str.contains('tmp17')].reset_index(drop=True)
labels=[('PreSlfAttn',m) for m in ['max','max-2nd max','max-mean','max-min','std']]+\
 [('PreCrssMdl',m) for m in ['max','max-2nd max','max-2nd max (sorted)','max-mean','max-min','top-25% mean','top-50% mean','top-25% minus rest','top-50% minus rest','std']]+\
 [('PrePrdct',m) for m in ['max','max-2nd max','max-mean','max-min','top-mean','top-mean minus rest','std']]+\
 [('LossSpec',m) for m in ['mean/out','mean/maxout','mean/out (no ext. gate)']]
assert len(labels)==len(t17)
t17['site']=[l[0] for l in labels]; t17['metric']=[l[1] for l in labels]
print(t17[['site','metric','acc','val_acc']].to_string())
t17.to_csv('reliability_runs.csv',index=False)
# fuzzy curated ablations (read from notes)
fz=pd.read_csv('fuzzy_runs.csv')
# budget curve
el=df[df.file.str.contains('ELITES')]
bud={'BQ-MulT':{}}
for e in (7,30):
    x=el[el.file.str.contains(f'={e}')]; bud['BQ-MulT'][e]=[float(x.acc.mean()),float(x.acc.std())]
bud['MulT']={1:0.77532,2:float(np.mean([0.770522,0.774520])),5:0.788380,30:0.789712}
# families raw accs for histogram & scatter
def fam(n,f):
    if 'tmp17' in f: return 'DGMA reliability (Fig. 2)'
    if 'fuzzy' in f: return 'FDF fuzzy (Fig. 4)'
    if 'standalone' in f: return 'FR stand-alone scalers (Fig. 1)'
    if 'ELITES' in f: return 'BQ-MulT (elite, 7-30 ep)'
    if 'res1' in f: return 'MulT+embedding (other chapter)'
    if n.startswith(('MULT10','MULT11')): return 'BQ-MulT'
    if n.startswith(('MULT8','MULT9')): return 'LSTM-query MulT'
    if n.startswith(('MULT012','MULT013')): return 'WoW-LSTM BQ-MulT'
    if n.startswith('multimodal'): return 'MulT'
    return 'Early MulT variants (MULT2-7)'
df['family']=[fam(n,f) for n,f in zip(df.net,df.file)]
raw={k:g.acc.round(4).tolist() for k,g in df.groupby('family')}
raw['MulT'].append(round(float(df[df.file.str.contains('res1')].iloc[4].acc),4))  # 2-epoch MulT baseline run logged in the embedding folder
sc=[dict(f=r.family,v=r.val_acc,t=r.acc) for r in df.itertuples() if pd.notna(r.val_acc) and 'other chapter' not in r.family]
pc={}
for k,g in df.groupby('family'):
    pc[k]=dict(n=len(g),neu=g.neu_a.mean(),hap=g.hap_a.mean(),sad=g.sad_a.mean(),ang=g.ang_a.mean(),neu_f=g.neu_f.mean(),hap_f=g.hap_f.mean(),sad_f=g.sad_f.mean(),ang_f=g.ang_f.mean(),acc=g.acc.mean(),std=g.acc.std(),best=g.acc.max(),
      collapsed=float((g.acc<=0.7601).mean()))
fa=[('5 groups, 3 bins, no metrics',0.7500),('5 groups, 5 bins',0.7807),('5 groups, 10 bins',0.7796),('groups 1-4, 10 bins',0.7838),('groups 1-3, 10 bins',0.7929),('groups 1-4, 4 bins',0.7929),
('prioritised {3,2,1}, 4 bins',0.7964),('prioritised {3,2}, 5 bins',0.7961),('prioritised {3}, 4 bins',0.7974),('prioritised {3}, 6 bins',0.7969),('all groups prioritised (1-7)',0.7604),('no fuzzy (mean-out)',0.7913),('no fuzzy (best run)',0.7977)]
nb=[(4,0.7964),(5,0.7969),(6,0.7956),(18,0.7950)]  # prioritised {3,2,1}
json.dump(dict(summary=S,budget=bud,raw=raw,scatter=sc,perclass=pc,fuzzy_ablation=fa,nbins=nb,
  reliability=t17[['site','metric','acc','val_acc','neu_a','neu_f']].to_dict('records')),open('data.json','w'),indent=1,default=float)
for k,v in pc.items(): print(k,v['n'],round(v['acc'],4),round(v['collapsed'],2))
print(bud)
