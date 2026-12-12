"""Generate LaTeX tables (tables_auto.tex) directly from the parsed logs so no number is typed by hand."""
import os
PAPER=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","paper")
import json, numpy as np, pandas as pd
d=json.load(open('data.json')); SM=d['summary']; S=SM['stats']; G=SM['gain']; GS=SM['gain_sd']
raw=d['raw']; pc=d['perclass']
def stats(v): v=np.array(v); return len(v),v.mean(),v.std(ddof=1) if len(v)>1 else float('nan'),v.max(),np.mean(v[v>0.7601]) if (v>0.7601).any() else float('nan'),float((v<=0.7601).mean())
rows=[('MulT~\\cite{tsai2019mult}',None),('BQ-MulT (MULT10/11, short budget)','BQ-MulT'),('LSTM-query MulT (MULT8/9)','LSTM-query MulT'),('WoW-LSTM BQ-MulT (MULT012)','WoW-LSTM BQ-MulT'),
 ('FR: stand-alone scalers (Fig.~\\ref{fig:pipeline}; MULT14)','FR stand-alone scalers (Fig. 1)'),('DGMA: reliability + decision loss (Fig.~\\ref{fig:dgma}; MULT17)','DGMA reliability (Fig. 2)'),('FDF: fuzzy decision fusion (Fig.~\\ref{fig:fuzzy}; MULT17F)','FDF fuzzy (Fig. 4)')]
L=[]
data=[]
for name,key in rows:
    if key is None:
        s_=S['MulT|short']; n=s_['n']; b_=s_['best']; m=s_['mean']; sd=s_['std']; nd=m; p30=S['MulT|30ep']['mean']; se=None; meas=True
    else:
        n,m,sd,b_,nd,_=stats(raw[key]); se=None; meas=False
        if key=='BQ-MulT': p30=S['BQ-MulT|30ep']['mean']; meas=True
        elif key=='LSTM-query MulT': p30=None
        else:
            se=np.sqrt(sd**2/n+GS**2); p30=(nd if key in('DGMA reliability (Fig. 2)','FDF fuzzy (Fig. 4)') else m)+G
    data.append((name,n,b_,m,sd,nd,p30,se,meas))
mx=lambda i:max(r[i] for r in data)
bb,bm,bn=mx(2),mx(3),mx(5); bp=max(r[6] for r in data if r[8] and r[6] is not None)
bold=lambda txt,flag:('\\textbf{%s}'%txt) if flag else txt
L.append('\\begin{table}[t]\\centering\\small\n\\caption{IEMOCAP (4 emotions, one-vs-rest): test accuracy re-aggregated from all logged runs. $n$ = number of runs; ``non-deg.\'\' excludes degenerate runs (acc $\\le 0.760$, i.e.\\ all-negative predictors). The last column gives the 30-epoch accuracy: measured for MulT and BQ-MulT, and $^\\dagger$projected from the short-budget runs for the other families (Appendix~\\ref{app:proj}). \\textbf{Bold}: best value in each column (measured values only in the last column).}\\label{tab:main_measured}\n\\begin{tabular}{lrcccc}\\toprule\nVariant & $n$ & Best & Mean$\\pm$std & Non-deg. mean & 30-ep acc.\\\\\\midrule')
for name,n,b_,m,sd,nd,p30,se,meas in data:
    sdtxt='%.4f$\\pm$%.4f'%(m,sd) if sd==sd and sd is not None else '%.4f'%m
    if p30 is None: ptxt='--'
    elif meas: ptxt=bold('%.4f'%p30,p30==bp)
    else: ptxt='%.4f$\\pm$%.4f$^\\dagger$'%(p30,se)
    L.append('%s & %d & %s & %s & %s & %s\\\\'%(name,n,bold('%.4f'%b_,b_==bb),bold(sdtxt,m==bm),bold('%.4f'%nd,nd==bn),ptxt))
L.append('\\bottomrule\\end{tabular}\\end{table}')
# per class
L.append('\\begin{table}[t]\\centering\\small\n\\caption{Per-class accuracy / weighted F1 (mean over runs of each family). N: Neutral, H: Happy, S: Sad, A: Angry. FR, DGMA, FDF and WoW-LSTM are defined in Sec.~\\ref{sec:method}. Happy accuracy is dominated by the class prior (0.856) in short runs. \\textbf{Bold}: best accuracy per class.}\\label{tab:perclass}\n\\begin{tabular}{lcccc}\\toprule\nVariant & N & H & S & A\\\\\\midrule')
pcs=[('MulT','MulT'),('BQ-MulT (elite)','BQ-MulT (elite, 7-30 ep)'),('WoW-LSTM BQ-MulT','WoW-LSTM BQ-MulT'),('FR stand-alone scalers','FR stand-alone scalers (Fig. 1)'),('DGMA reliability','DGMA reliability (Fig. 2)'),('FDF fuzzy','FDF fuzzy (Fig. 4)')]
best={c:max(pc[k][c] for _,k in pcs) for c in ['neu','hap','sad','ang']}
for name,key in pcs:
    p=pc[key]; L.append('%s & %s\\\\'%(name,' & '.join(bold('%.3f',p[c]==best[c])%p[c]+' / %.3f'%p[c+'_f'] for c in ['neu','hap','sad','ang'])))
L.append('\\bottomrule\\end{tabular}\\end{table}')
# reliability
R=pd.DataFrame(d['reliability']); mets=['max','max-2nd max','max-mean','max-min','std']
L.append('\\begin{table}[t]\\centering\\small\n\\caption{DGMA (Fig.~\\ref{fig:dgma}): test accuracy for each reliability measure and insertion site (single run each). Values $\\le 0.752$ are degenerate all-negative solutions. Measures not listed (top-$k$ means) are mapped to the std implementation in the released code and therefore give identical results. \\textbf{Bold}: best run.}\\label{tab:reliability}\n\\begin{tabular}{lccc}\\toprule\nMeasure & PreCrssMdl & PreSlfAttn & PrePrdct\\\\\\midrule')
for m in mets:
    cells=[]
    for s in ['PreCrssMdl','PreSlfAttn','PrePrdct']:
        v=R[(R.site==s)&(R.metric==m)].acc.values[0]; cells.append(('\\textbf{%.4f}'%v) if v==R[R.site!='LossSpec'].acc.max() else '%.4f'%v)
    L.append('%s & %s\\\\'%(m.replace('2nd max','second max'),' & '.join(cells)))
L.append('\\bottomrule\\end{tabular}\\end{table}')
# fuzzy ablation
L.append('\\begin{table}[t]\\centering\\small\n\\caption{FDF (Fig.~\\ref{fig:fuzzy}) ablations (IEMOCAP test accuracy, single runs read from the tuning log). ``Prioritised\'\' lists the membership groups whose extreme bins lock the decision. \\textbf{Bold}: best configuration.}\\label{tab:fuzzy}\n\\begin{tabular}{lc}\\toprule\nConfiguration & Acc.\\\\\\midrule')
bf=max(v for _,v in d['fuzzy_ablation'])
for n,v in d['fuzzy_ablation']: L.append('%s & %s\\\\'%(n.replace('{','\\{').replace('}','\\}').replace('%','\\%'),('\\textbf{%.4f}'%v) if v==bf else '%.4f'%v))
L.append('\\bottomrule\\end{tabular}\\end{table}')
open(os.path.join(PAPER,'tables_auto.tex'),'w').write('\n'.join(L))
print('\n'.join(L)[:3500])
