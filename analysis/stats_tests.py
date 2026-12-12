"""Hypothesis tests between variant families (runs are treated as independent trials for now -- see paper, Sec. on limitations).
Outputs tables_stats.tex and stats.json. Re-run after seeds are added."""
import os
PAPER=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","paper")
import json, numpy as np
from scipy import stats
d=json.load(open('data.json')); raw={k:np.array(v) for k,v in d['raw'].items()}
rng=np.random.default_rng(0)
DEG=0.7601
base='BQ-MulT'
names={'WoW-LSTM BQ-MulT':'WoW-LSTM BQ-MulT','FR stand-alone scalers (Fig. 1)':'FR (stand-alone)','DGMA reliability (Fig. 2)':'DGMA','FDF fuzzy (Fig. 4)':'FDF'}
def boot_ci(a,b,n=10000):
    diffs=[rng.choice(a,len(a)).mean()-rng.choice(b,len(b)).mean() for _ in range(n)]
    return np.percentile(diffs,[2.5,97.5])
def cliff(a,b):
    gt=sum((x>b).sum() for x in a); lt=sum((x<b).sum() for x in a); return (gt-lt)/(len(a)*len(b))
def holm(p):
    p=np.array(p); o=np.argsort(p); adj=np.empty(len(p)); run=0
    for r,i in enumerate(o):
        run=max(run,(len(p)-r)*p[i]); adj[i]=min(1,run)
    return adj
res={}
def block(filt,label):
    rows=[]
    b=filt(raw[base])
    for k,nm in names.items():
        a=filt(raw[k]); wt=stats.ttest_ind(a,b,equal_var=False); mw=stats.mannwhitneyu(a,b,alternative='two-sided')
        lo,hi=boot_ci(a,b); rows.append(dict(name=nm,n=len(a),nb=len(b),delta=a.mean()-b.mean(),lo=lo,hi=hi,pw=wt.pvalue,pm=mw.pvalue,cd=cliff(a,b)))
    for key,arr in (('pw',[r['pw'] for r in rows]),('pm',[r['pm'] for r in rows])):
        for r,a in zip(rows,holm(arr)): r[key+'_h']=a
    res[label]=rows
block(lambda x:x,'all'); block(lambda x:x[x>DEG],'nondeg')
# degenerate fractions (Fisher exact vs BQ-MulT)
deg=[]
b=raw[base]
for k,nm in names.items():
    a=raw[k]; t=[[int((a<=DEG).sum()),int((a>DEG).sum())],[int((b<=DEG).sum()),int((b>DEG).sum())]]
    o,p=stats.fisher_exact(t); deg.append(dict(name=nm,k=t[0][0],n=len(a),kb=t[1][0],nb=len(b),p=p))
ph=holm([r['p'] for r in deg]); [r.update(p_h=x) for r,x in zip(deg,ph)]
res['degenerate']=deg
# one-sample tests
one=[]
el=np.array([0.7817164,0.7921109,0.7899787,0.7958422,0.7910448,0.7926058,0.7926058]) # placeholder replaced below
import pandas as pd
df=pd.read_csv('all_runs.csv'); e30=df[df.file.str.contains('=30')].acc.values
t=stats.ttest_1samp(e30,0.789712); w=stats.wilcoxon(e30-0.789712) if len(e30)>5 else None
one.append(dict(test='BQ-MulT elite (30 ep) vs MulT (30 ep, single run 0.7897)',n=len(e30),mean=e30.mean(),p_t=t.pvalue,p_w=(w.pvalue if w else None)))
fz=raw['FDF fuzzy (Fig. 4)']; fzn=fz[fz>DEG]
t=stats.ttest_1samp(fzn,0.7913); w=stats.wilcoxon(fzn-0.7913)
one.append(dict(test='FDF (non-degenerate) vs same network with plain mean decision (0.7913)',n=len(fzn),mean=fzn.mean(),p_t=t.pvalue,p_w=w.pvalue))
x=df.dropna(subset=['val_acc']); x=x[~x.file.str.contains('res1')]
g30=(x[x.file.str.contains('=30')].val_acc-x[x.file.str.contains('=30')].acc).values
gsh=(x[~x.file.str.contains('ELITES')].val_acc-x[~x.file.str.contains('ELITES')].acc).values
for nm,g in (('val$-$test gap, 30-epoch runs',g30),('val$-$test gap, short-budget runs',gsh)):
    t=stats.ttest_1samp(g,0); w=stats.wilcoxon(g)
    one.append(dict(test=nm+' ($H_0$: gap $=0$)',n=len(g),mean=g.mean(),p_t=t.pvalue,p_w=w.pvalue))
res['one']=one
# insertion site effect within DGMA (non-degenerate), Kruskal-Wallis
R=pd.read_csv('reliability_runs.csv'); R=R[(R.site!='LossSpec')&(R.acc>DEG)]
groups=[g.acc.values for _,g in R.groupby('site')]
kw=stats.kruskal(*groups); res['site']=dict(p=kw.pvalue,n=[len(g) for g in groups],means=[float(g.mean()) for g in groups])
json.dump(res,open('stats.json','w'),indent=1,default=float)
# ---- LaTeX
def pf(p): return '$<$0.001' if p<0.001 else '%.3f'%p
def star(p): return '\\textbf{%s}'%pf(p) if p<0.05 else pf(p)
L=['\\begin{table}[t]\\centering\\small\\caption{Hypothesis tests of each variant against BQ-MulT (short-budget runs). $\\Delta$: difference of mean accuracy; CI: bootstrap 95\\% interval; $p$: Welch $t$-test and Mann--Whitney $U$ test, Holm-adjusted over the four comparisons; $\\delta$: Cliff\'s delta. \\textbf{Bold}: adjusted $p<0.05$. Runs are different configurations treated as independent trials; this is provisional until multi-seed runs are available.}\\label{tab:stats}',
'\\resizebox{\\linewidth}{!}{\\begin{tabular}{lrrcccc}\\toprule',
'Variant & $n$ & $n_{\\text{BQ}}$ & $\\Delta$ [95\\% CI] & $p_{\\text{Welch}}$ & $p_{\\text{MWU}}$ & $\\delta$\\\\\\midrule']
for lab,title in (('all','All runs'),('nondeg','Non-degenerate runs only (accuracy $>0.760$)')):
    L.append('\\multicolumn{7}{l}{\\emph{%s}}\\\\'%title)
    for r in res[lab]:
        L.append('%s & %d & %d & %+.4f [%+.4f, %+.4f] & %s & %s & %+.2f\\\\'%(r['name'],r['n'],r['nb'],r['delta'],r['lo'],r['hi'],star(r['pw_h']),star(r['pm_h']),r['cd']))
    L.append('\\midrule')
L[-1]='\\bottomrule'; L.append('\\end{tabular}}\\end{table}')
L+=['\\begin{table}[t]\\centering\\small\\caption{Further tests. Top: share of degenerate runs (accuracy $\\le0.760$) compared with BQ-MulT (Fisher exact test, Holm-adjusted). Bottom: one-sample tests ($t$-test and Wilcoxon signed-rank). \\textbf{Bold}: $p<0.05$.}\\label{tab:stats2}',
'\\resizebox{\\linewidth}{!}{\\begin{tabular}{lrrr}\\toprule','\\multicolumn{4}{l}{\\emph{Degenerate-run rate vs.\\ BQ-MulT (%d/%d degenerate)}}\\\\'%(deg[0]['kb'],deg[0]['nb']),'Variant & degenerate / $n$ & $p_{\\text{Fisher}}$ (Holm) & \\\\\\midrule']
for r in deg: L.append('%s & %d / %d & %s & \\\\'%(r['name'],r['k'],r['n'],star(r['p_h'])))
L+=['\\midrule','\\multicolumn{4}{l}{\\emph{One-sample tests}}\\\\','Hypothesis & $n$ & $p_t$ & $p_{\\text{Wilcoxon}}$\\\\\\midrule']
for r in one: L.append('%s (mean %.4f) & %d & %s & %s\\\\'%(r['test'],r['mean'],r['n'],star(r['p_t']),star(r['p_w']) if r['p_w'] is not None else '--'))
L+=['\\midrule','\\multicolumn{4}{l}{\\emph{DGMA insertion site (non-degenerate runs): Kruskal--Wallis over PreCrssMdl / PreSlfAttn / PrePrdct}}\\\\','$n$ per site: %s & & %s & \\\\'%(', '.join(map(str,res['site']['n'])),star(res['site']['p'])),'\\bottomrule\\end{tabular}}\\end{table}']
open(os.path.join(PAPER,'tables_stats.tex'),'w').write('\n'.join(L))
print(json.dumps(res,indent=1,default=float)[:3500])
