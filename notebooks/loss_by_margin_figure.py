# Data behind the item-level figure in Section 4.6: loss rate against the base
# model's probability margin, one curve per resource tier, for Gemma 4 (31B)
# under Direct evaluation, over the items the base model answers correctly.
# Bands are 95% Wilson intervals on the proportion in each bin.
import numpy as np, pandas as pd
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts', 'paper'))
from common import load_items

OUT = os.environ.get('FIGURE_DATA_DIR', '.')
TIERS = ['Super_High','High','Mid','Low_Zero']
EDGES = [0,1,2,3,4,6,8,12,20,100]

c = ['Language','Type','CT','Method','Model_Full','Acc','Resource_Tier',
     'LogProb_Correct','LogProb_Wrong','Doc_ID']
x = load_items('gemma4', 'results', columns=c)
x = x[(x.Method=='direct') & (x.Model_Full.str.contains('31B', case=False))]
b = x[x.Type=='base'].rename(columns={'Acc':'Acc_b'})
b['margin'] = b.LogProb_Correct - b.LogProb_Wrong
p = x[(x.Type=='PT')&(x.CT==True)].rename(columns={'Acc':'Acc_p'})[['Language','Doc_ID','Acc_p']]
m = b.merge(p, on=['Language','Doc_ID'])
bc = m[m.Acc_b==1].copy()
bc['lost'] = (bc.Acc_p==0).astype(int)
bc['bin'] = pd.cut(bc.margin, bins=EDGES, right=True)

def wilson(k, n, z=1.96):
    ph = k/n; den = 1+z*z/n
    ctr = (ph + z*z/(2*n))/den
    half = z*np.sqrt(ph*(1-ph)/n + z*z/(4*n*n))/den
    return ctr-half, ctr+half

for t in TIERS:
    rows = []
    for i, iv in enumerate(bc.bin.cat.categories, start=1):
        g = bc[(bc.bin==iv) & (bc.Resource_Tier==t)]
        n, k = len(g), int(g.lost.sum())
        lo, hi = wilson(k, n)
        rows.append((i, k/n*100, lo*100, hi*100, n))
    df = pd.DataFrame(rows, columns=['bin','rate','lo','hi','n'])
    df.round(2).to_csv(f'{OUT}/loss_by_margin_gemma4_{t}.dat', sep=' ', index=False)
    print(t, df.n.sum(), 'items ->', f'{OUT}/loss_by_margin_gemma4_{t}.dat')
print('\ntotal base-correct items:', len(bc))
