import re, glob, os, json
import pandas as pd
import sys
# usage: python parse_results.py <results_dir>   (default: ../results)
ROOT=sys.argv[1] if len(sys.argv)>1 else '../results'
files=[f for f in glob.glob(ROOT+'/**/*.txt',recursive=True)]
pat=re.compile(r'acc = (?P<acc>0\.\d+)\s*\n\s*Neutral: acc = (?P<na>[\d.]+), f1 = (?P<nf>[\d.]+)\s*\n\s*Happy: acc = (?P<ha>[\d.]+), f1 = (?P<hf>[\d.]+)\s*\n\s*Sad: acc = (?P<sa>[\d.]+), f1 = (?P<sf>[\d.]+)\s*\n\s*Angry: acc = (?P<aa>[\d.]+), f1 = (?P<af>[\d.]+)')
rows=[]
for f in sorted(files):
    t=open(f,errors='ignore').read().replace('**','')
    last=0; net=None
    for m in pat.finditer(t):
        pre=t[last:m.start()]
        nets=re.findall(r'network type: *([^\n]+)',pre)
        if nets: net=nets[-1].strip()
        v=re.findall(r'val_acc = ([\d.]+)',pre)
        ep=re.findall(r'epochs? *= *(\d+)',pre,flags=re.I)
        epc=re.findall(r'epoch: +(\d+)',pre)
        rows.append(dict(file=os.path.relpath(f,ROOT),net=net,val_acc=float(v[-1]) if v else None,
            epochs_note=ep[-1] if ep else None,last_epoch=int(epc[-1])+1 if epc else None,
            acc=float(m['acc']),neu_a=float(m['na']),neu_f=float(m['nf']),hap_a=float(m['ha']),hap_f=float(m['hf']),
            sad_a=float(m['sa']),sad_f=float(m['sf']),ang_a=float(m['aa']),ang_f=float(m['af']),
            note=re.sub(r'\s+',' ',re.sub(r'\d+it \[.*?\]|validation performance:|val_acc.*?\n|epoch:.*?\n','',pre[-400:]))[-250:]))
        last=m.end()
df=pd.DataFrame(rows)
df=df[~df.file.str.contains('epochs=10')]   # ELITES_with_epochs=10.txt is a verbatim copy of the 7-epoch file
df.to_csv('all_runs.csv',index=False)
print(df.groupby('file').size())
print(df.groupby(['file','net']).size().to_string())
