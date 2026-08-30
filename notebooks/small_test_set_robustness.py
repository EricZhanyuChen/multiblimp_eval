# Appendix D.4. Does the Low/Zero tier result survive dropping its smallest
# test sets? Same machinery as tax_bootstrap_intervals.ipynb: equal weight across
# languages, and languages whose base accuracy is at or below chance at any
# Gemma 3 size are excluded from the tax. No single cutoff is chosen; the whole
# sweep is reported.
import numpy as np, pandas as pd

R = 'results'
N_BOOT = 10000
rng = np.random.default_rng(42)
SIZES_G3 = ['1B','4B','12B','27B']
TIERS = ['Super_High','High','Mid','Low_Zero']
FAMILIES = ['gemma3','gemma4','llama','qwen3','qwen35','tinyaya']
LARGEST = {'Gemma 3 (27B)':('gemma-3-27b-pt','gemma-3-27b-it'),
           'Gemma 4 (31B)':('gemma-4-31B','gemma-4-31B-it'),
           'Llama 3 (8B)':('Llama-3.1-8B','Llama-3.1-8B-Instruct'),
           'Qwen 3 (30B)':('Qwen3-30B-A3B-Base','Qwen3-30B-A3B'),
           'Qwen 3.5 (35B)':('Qwen3.5-35B-A3B-Base','Qwen3.5-35B-A3B'),
           'Tiny-Aya (3.35B)':('tiny-aya-base','tiny-aya-global')}

df = pd.concat([pd.read_csv(f'{R}/{d}/aggregate_summary.csv') for d in FAMILIES], ignore_index=True)
base = df[(df.Type=='base') & (df.CT==False)]
pt   = df[(df.Type=='PT')   & (df.CT==True)]

# per-language test-set size, and its check against the published total
nmap = df.groupby('Language')['N_Samples'].agg(['min','max','nunique'])
assert (nmap['nunique']==1).all(), 'N_Samples varies within a language'
N = nmap['min'].astype(int)
print(f'languages {len(N)} | sum of N_Samples {N.sum():,} | min {N.min()} ({N.idxmin()}) | max {N.max()} ({N.idxmax()})')

def boot_ci(v):
    v = np.asarray(v, float)
    b = v[rng.integers(0, len(v), size=(N_BOOT, len(v)))].mean(axis=1)
    return np.percentile(b, 2.5), np.percentile(b, 97.5)

# ---- Figure 2 setup: Gemma3 normalized tax
g3b = base[(base.Model_Family=='Gemma3') & (base.Method=='direct')]
g3p = pt[(pt.Model_Family=='Gemma3') & (pt.Method=='direct')]
m = g3b.merge(g3p, on=['Language','Size','Resource_Tier'], suffixes=('_b','_p'))
bad = m[m.Accuracy_b <= 0.5].Language.unique()
m = m[~m.Language.isin(bad)].copy()
m['norm_tax'] = (m.Accuracy_b - m.Accuracy_p)/(m.Accuracy_b - 0.5)*100
m['N'] = m.Language.map(N)
lz = m[m.Resource_Tier=='Low_Zero']
langs = lz[['Language','N']].drop_duplicates().sort_values('N')
print(f'\nLow/Zero after the base-accuracy exclusion: {len(langs)} languages')
print('  ' + ' '.join(f'{r.Language}:{r.N}' for r in langs.itertuples()))

print('\n===== A. Low/Zero normalized tax (%) after dropping the k smallest test sets =====')
print(f'{"dropped":>7} {"n":>3} {"cutoff":>7} ' + ' '.join(f'{s:>18}' for s in SIZES_G3))
for k in range(0, 13):
    keep = set(langs.Language[k:])
    sub = lz[lz.Language.isin(keep)]
    cut = int(langs.N.iloc[k]) if k < len(langs) else None
    cells = []
    for s in SIZES_G3:
        v = sub[sub.Size==s]['norm_tax'].values
        lo, hi = boot_ci(v)
        cells.append(f'{v.mean():5.1f} [{lo:5.1f},{hi:5.1f}]')
    print(f'{k:>7} {len(keep):>3} {"N>="+str(cut):>7} ' + ' '.join(f'{c:>18}' for c in cells))

print('\n===== B. same, by absolute cutoff on test-set size =====')
print(f'{"cutoff":>8} {"n":>3} ' + ' '.join(f'{s:>18}' for s in SIZES_G3))
for c in [0, 20, 50, 100, 200, 500]:
    keep = set(langs.Language[langs.N >= c])
    sub = lz[lz.Language.isin(keep)]
    cells = []
    for s in SIZES_G3:
        v = sub[sub.Size==s]['norm_tax'].values
        lo, hi = boot_ci(v)
        cells.append(f'{v.mean():5.1f} [{lo:5.1f},{hi:5.1f}]')
    print(f'{"N>="+str(c):>8} {len(keep):>3} ' + ' '.join(f'{x:>18}' for x in cells))

print('\n===== C. does Low/Zero stay the highest tier at 27B? =====')
print(f'{"dropped":>7} ' + ' '.join(f'{t:>18}' for t in TIERS))
for k in [0, 3, 6, 9, 12]:
    keep = set(langs.Language[k:])
    cells = []
    for t in TIERS:
        sub = m[(m.Resource_Tier==t) & (m.Size=='27B')]
        if t == 'Low_Zero':
            sub = sub[sub.Language.isin(keep)]
        v = sub['norm_tax'].values
        lo, hi = boot_ci(v)
        cells.append(f'{v.mean():5.1f} [{lo:5.1f},{hi:5.1f}]')
    print(f'{k:>7} ' + ' '.join(f'{c:>18}' for c in cells))

print('\n===== D. paired 12B->27B difference in Low/Zero under the same sweep =====')
w_all = lz.pivot_table(index='Language', columns='Size', values='norm_tax')[SIZES_G3]
print(f'{"dropped":>7} {"n":>3} {"mean diff":>10} {"95% CI":>20} {"p":>7} {"up/total":>9}')
for k in range(0, 13):
    keep = list(langs.Language[k:])
    d = (w_all.loc[keep,'27B'] - w_all.loc[keep,'12B']).dropna().values
    b = d[rng.integers(0, len(d), size=(N_BOOT, len(d)))].mean(axis=1)
    p = 2*min((b<=0).mean(), (b>=0).mean())
    print(f'{k:>7} {len(d):>3} {d.mean():>+10.1f} '
          f'{f"[{np.percentile(b,2.5):.1f}, {np.percentile(b,97.5):.1f}]":>20} {p:>7.3f} {(d>0).sum():>4}/{len(d)}')

print('\n===== E. Table 2 Low/Zero Direct accuracy (%) under the same sweep =====')
lz_all = [l for l in df[df.Resource_Tier=='Low_Zero'].Language.unique()]
order = sorted(lz_all, key=lambda l: N[l])
print(f'{"dropped":>7} {"n":>3} ' + ' '.join(f'{lab.split(" (")[0]:>13}' for lab in LARGEST))
for k in [0, 3, 6, 9, 12]:
    keep = set(order[k:])
    cells = []
    for lab,(mb,mp) in LARGEST.items():
        b = base[(base.Model_Full==mb)&(base.Method=='direct')&(base.Language.isin(keep))]['Accuracy'].mean()*100
        p_ = pt[(pt.Model_Full==mp)&(pt.Method=='direct')&(pt.Language.isin(keep))]['Accuracy'].mean()*100
        cells.append(f'{b:5.1f}/{p_:5.1f}')
    print(f'{k:>7} {len(keep):>3} ' + ' '.join(f'{c:>13}' for c in cells))
print('(each cell: base / post-trained)')
print('\nsmallest Low/Zero test sets overall:', [(l,int(N[l])) for l in order[:12]])
