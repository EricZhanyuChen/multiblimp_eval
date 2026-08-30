# Independent re-run of flip_breakdown.ipynb, to check that its numbers reproduce.
import numpy as np, pandas as pd
from scipy import stats
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts', 'paper'))
from common import load_items

R = 'results'
COLS = ['Language','Size','Type','CT','Method','Doc_ID','Resource_Tier',
        'Grammatical_Feature','Distance','Num_Attractors','Acc',
        'LogProb_Correct','LogProb_Wrong']

df = load_items('gemma4', R, columns=COLS)
d = df[df.Method == 'direct']
base = d[d.Type == 'base']
pt = d[(d.Type == 'PT') & (d.CT == True)]
pt_small = pt[['Language','Doc_ID','Size','Acc']].rename(columns={'Acc':'Acc_p'})
m = base.rename(columns={'Acc':'Acc_b'}).merge(pt_small, on=['Language','Doc_ID','Size'])
m['margin_b'] = m.LogProb_Correct - m.LogProb_Wrong
m31 = m[m.Size == '31B'].copy()
print(f'paired items all sizes {len(m):,} | 31B {len(m31):,}\n')

print('== 1. transition matrix ==')
for lab, mm in [('31B', m31)] + [(s, m[m.Size==s]) for s in ['E2B','E4B','26B-A4B']] + [('pooled', m)]:
    bb=((mm.Acc_b==1)&(mm.Acc_p==1)).mean()*100; ww=((mm.Acc_b==0)&(mm.Acc_p==0)).mean()*100
    bw=((mm.Acc_b==1)&(mm.Acc_p==0)).mean()*100; wb=((mm.Acc_b==0)&(mm.Acc_p==1)).mean()*100
    print(f'  {lab:10s} both✓ {bb:5.1f} both✗ {ww:5.1f} lost {bw:5.1f} gained {wb:4.1f} ratio {bw/wb:4.1f}:1')

print('\n== 2. base margin, lost vs kept (31B) ==')
bc = m31[m31.Acc_b==1].copy(); bc['lost'] = (bc.Acc_p==0).astype(int)
L, K = bc[bc.lost==1], bc[bc.lost==0]
print(f'  base-correct {len(bc):,} | lost {len(L):,} ({bc.lost.mean()*100:.1f}%)')
print(f'  median margin lost {L.margin_b.median():.2f} vs kept {K.margin_b.median():.2f}')
u = stats.mannwhitneyu(L.margin_b, K.margin_b, alternative='less')
print(f'  AUC {1-u.statistic/(len(L)*len(K)):.3f} | p {u.pvalue:.2e}')

print('\n== 3. loss rate by tier (31B) ==')
t = bc.groupby('Resource_Tier')['lost'].agg(['mean','count'])
for k in ['Super_High','High','Mid','Low_Zero']:
    if k in t.index: print(f'  {k:12s} {t.loc[k,"mean"]*100:5.1f}%  n={t.loc[k,"count"]:,}')

print('\n== 4. loss rate by agreement feature (31B) ==')
t = bc.groupby('Grammatical_Feature')['lost'].agg(['mean','count']).sort_values('mean', ascending=False)
for k, r in t.iterrows():
    if r['count'] >= 500: print(f'  {str(k):12s} {r["mean"]*100:5.1f}%  n={int(r["count"]):,}')

print('\n== 5. cross-family ==')
FAMS = {'gemma3':'27b','gemma4':'31B','llama':'3.1-8B','qwen3':'30B-A3B','qwen35':'35B-A3B','tinyaya':'aya'}
X = ['Language','Type','CT','Method','Doc_ID','Resource_Tier','Acc','LogProb_Correct','LogProb_Wrong','Model_Full']
print(f'  {"family":8s} {"n":>9s} {"lost%":>6s} {"gain%":>6s} {"ratio":>6s} {"AUC":>6s} {"SH%":>6s} {"LZ%":>6s}')
for fam, key in FAMS.items():
    x = load_items(fam, R, columns=X)
    x = x[(x.Method=='direct') & (x.Model_Full.str.contains(key, case=False))]
    xb = x[x.Type=='base'].rename(columns={'Acc':'Acc_b'})
    xp = x[(x.Type=='PT')&(x.CT==True)][['Language','Doc_ID','Acc']].rename(columns={'Acc':'Acc_p'})
    xm = xb.merge(xp, on=['Language','Doc_ID'])
    lost=((xm.Acc_b==1)&(xm.Acc_p==0)).mean()*100; gain=((xm.Acc_b==0)&(xm.Acc_p==1)).mean()*100
    xc = xm[xm.Acc_b==1].copy(); xc['margin'] = xc.LogProb_Correct-xc.LogProb_Wrong
    A,B = xc[xc.Acc_p==0], xc[xc.Acc_p==1]
    u = stats.mannwhitneyu(A.margin, B.margin, alternative='less')
    auc = 1-u.statistic/(len(A)*len(B))
    tier = xc.assign(l=(xc.Acc_p==0)).groupby('Resource_Tier')['l'].mean()*100
    print(f'  {fam:8s} {len(xm):>9,} {lost:6.1f} {gain:6.1f} {lost/gain:6.1f} {auc:6.3f} '
          f'{tier.get("Super_High",np.nan):6.1f} {tier.get("Low_Zero",np.nan):6.1f}')
