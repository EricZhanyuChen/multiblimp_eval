# Cross-family version of the margin-controlled logistic regression in
# flip_breakdown.ipynb, which only covers Gemma 4 (31B). Section 4.6 quotes the
# range this produces: after controlling for the base model's probability
# margin, how much more likely is a Low/Zero item to be lost than a Super High
# one, in each of the six families.
import numpy as np, pandas as pd
from scipy import stats
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts', 'paper'))
from common import load_items

R = 'results'
FAMS = {'gemma3':'27b', 'gemma4':'31B', 'llama':'3.1-8B',
        'qwen3':'30B-A3B', 'qwen35':'35B-A3B', 'tinyaya':'aya'}
COLS = ['Language','Type','CT','Method','Doc_ID','Resource_Tier','Model_Full',
        'Grammatical_Feature','Distance','Num_Attractors','Acc',
        'LogProb_Correct','LogProb_Wrong']

def logit_fit(X, y):
    X = np.column_stack([np.ones(len(X)), X])
    beta = np.zeros(X.shape[1])
    for _ in range(50):
        eta = X @ beta
        p = 1/(1+np.exp(-eta))
        W = p*(1-p)
        H = X.T @ (X * W[:, None])
        g = X.T @ (y - p)
        step = np.linalg.solve(H + 1e-8*np.eye(len(beta)), g)
        beta += step
        if np.abs(step).max() < 1e-8:
            break
    se = np.sqrt(np.diag(np.linalg.inv(H + 1e-8*np.eye(len(beta)))))
    z = beta/se
    return beta, se, 2*stats.norm.sf(np.abs(z))

rows = []
for fam, key in FAMS.items():
    x = load_items(fam, R, columns=COLS)
    x = x[(x.Method == 'direct') & (x.Model_Full.str.contains(key, case=False))]
    model_full = sorted(x.Model_Full.unique())
    xb = x[x.Type == 'base'].rename(columns={'Acc':'Acc_b'})
    xp = x[(x.Type == 'PT') & (x.CT == True)][['Language','Doc_ID','Acc']].rename(columns={'Acc':'Acc_p'})
    m = xb.merge(xp, on=['Language','Doc_ID'])
    bc = m[m.Acc_b == 1].copy()
    bc['lost'] = (bc.Acc_p == 0).astype(int)
    bc['margin_b'] = bc.LogProb_Correct - bc.LogProb_Wrong

    raw = bc.groupby('Resource_Tier')['lost'].agg(['mean','count'])
    print(f'\n===== {fam}  models={model_full} =====', flush=True)
    print(f'  paired items {len(m):,} | base-correct {len(bc):,} | overall lost {bc.lost.mean()*100:.1f}%')
    print('  raw loss rate by tier:', ' '.join(
        f'{k}={raw.loc[k,"mean"]*100:.1f}%(n={raw.loc[k,"count"]:,})'
        for k in ['Super_High','High','Mid','Low_Zero'] if k in raw.index))

    bc2 = bc[bc.Distance.notna() & (bc.Distance >= 0)].copy()
    common = bc2.Grammatical_Feature.value_counts()
    common = common[common >= 1000].index
    bc2 = bc2[bc2.Grammatical_Feature.isin(common)]
    zs = lambda v: (v - v.mean())/v.std()
    feats = pd.DataFrame({
        'z_margin': zs(bc2.margin_b),
        'z_log_distance': zs(np.log1p(bc2.Distance.astype(float))),
        'z_num_attractors': zs(bc2.Num_Attractors.astype(float)),
    })
    for t in ['High','Mid','Low_Zero']:
        feats[f'tier_{t}'] = (bc2.Resource_Tier == t).astype(float).values
    ref_feat = bc2.Grammatical_Feature.mode()[0]
    for f in common:
        if f != ref_feat:
            feats[f'feat_{f}'] = (bc2.Grammatical_Feature == f).astype(float).values
    assert np.isfinite(feats.values).all()

    beta, se, pv = logit_fit(feats.values, bc2.lost.values)
    out = pd.DataFrame({'coef': beta, 'se': se, 'p': pv},
                       index=['intercept']+list(feats.columns))
    print(f'  regression sample {len(bc2):,} | ref tier=Super_High, ref feature={ref_feat}')
    print(out.round(3).to_string(), flush=True)
    r = {'family': fam, 'n_reg': len(bc2)}
    for t in ['High','Mid','Low_Zero']:
        r[f'{t}_coef'] = out.loc[f'tier_{t}','coef']
        r[f'{t}_se']   = out.loc[f'tier_{t}','se']
        r[f'{t}_p']    = out.loc[f'tier_{t}','p']
        r[f'{t}_OR']   = np.exp(out.loc[f'tier_{t}','coef'])
    r['z_margin_coef'] = out.loc['z_margin','coef']
    for k in ['Super_High','Low_Zero']:
        r[f'raw_{k}'] = raw.loc[k,'mean']*100 if k in raw.index else np.nan
    r['raw_ratio'] = r['raw_Low_Zero']/r['raw_Super_High']
    rows.append(r)
    del x, xb, xp, m, bc, bc2, feats

S = pd.DataFrame(rows)
print('\n\n===== SUMMARY: Low/Zero vs Super-High, controlled for margin =====')
print(S[['family','n_reg','z_margin_coef','Low_Zero_coef','Low_Zero_se','Low_Zero_p',
         'Low_Zero_OR','raw_Super_High','raw_Low_Zero','raw_ratio']].round(3).to_string(index=False))
print('\n===== all tier coefficients (log-odds vs Super-High) =====')
print(S[['family','High_coef','Mid_coef','Low_Zero_coef',
         'High_OR','Mid_OR','Low_Zero_OR']].round(3).to_string(index=False))
S.to_csv('loss_by_tier_controlling_margin.csv', index=False)
