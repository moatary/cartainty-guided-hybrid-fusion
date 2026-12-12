import re, pandas as pd
import sys
# usage: python parse_fuzzy.py <results_dir>   (default: ../results)
ROOT=(sys.argv[1] if len(sys.argv)>1 else '../results').rstrip('/')+'/results4_modality_prioritizer/'
t=open(ROOT+'tmp_interpretableCertaintyInspiredfuzzydecision.txt').read().replace('**','')
pat=re.compile(r'acc = (?P<acc>0\.\d+)\s*\n\s*Neutral: acc = (?P<na>[\d.]+), f1 = (?P<nf>[\d.]+)\s*\n\s*Happy: acc = (?P<ha>[\d.]+), f1 = (?P<hf>[\d.]+)\s*\n\s*Sad: acc = (?P<sa>[\d.]+), f1 = (?P<sf>[\d.]+)\s*\n\s*Angry: acc = (?P<aa>[\d.]+), f1 = (?P<af>[\d.]+)')
cfg={}; last=0; rows=[]
for m in pat.finditer(t):
    pre=t[last:m.start()]; last=m.end()
    for k,v in re.findall(r'^\s*([A-Za-z0-9_]+) *= *([A-Za-z0-9_.]+)\s*$',pre,flags=re.M):
        if k in('val_acc','val_loss','acc'): continue
        cfg[k]=v
    va=re.findall(r'val_acc = ([\d.]+)',pre)
    lab=[l.strip() for l in pre.split('\n') if l.strip() and not re.search(r'=|validation|best model|Neutral|Happy|Sad|Angry|^#|2720it',l)]
    r=dict(cfg); r.update(acc=float(m['acc']),val_acc=float(va[-1]) if va else None,
      neu=float(m['na']),hap=float(m['ha']),sad=float(m['sa']),ang=float(m['aa']),
      neu_f=float(m['nf']),hap_f=float(m['hf']),sad_f=float(m['sf']),ang_f=float(m['af']),label=' | '.join(lab)[:80])
    rows.append(r)
df=pd.DataFrame(rows)
df.to_csv('fuzzy_runs.csv',index=False)
pd.set_option('display.width',300); pd.set_option('display.max_columns',40); pd.set_option('display.max_rows',100)
cols=[c for c in df.columns if c.startswith('enabled') or c.startswith('tunable_num') or c.startswith('prior') or c.startswith('metric') ]
print(df[cols+['acc','val_acc','label']].to_string())
