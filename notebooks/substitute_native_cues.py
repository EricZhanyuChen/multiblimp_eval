# Appendix D.6. For 13 of the 36 Low/Zero languages the native-language cue is a
# substitute rather than a translation of the English instruction. This asks
# whether those languages show a systematically different Prompt Gain
# (native-prompted accuracy minus direct accuracy), which would mean the tier's
# mean Prompt Gain is an artefact of how the cues were written.
import argparse, json
import numpy as np, pandas as pd
import statsmodels.formula.api as smf

FAMILIES = ['gemma3', 'gemma4', 'llama', 'qwen3', 'qwen35', 'tinyaya']

ap = argparse.ArgumentParser()
ap.add_argument('--results_dir', default='results')
ap.add_argument('--substitute_list', default='data/substitute_cue_languages.json')
args = ap.parse_args()

SUB = set(json.load(open(args.substitute_list)))
print(f'{len(SUB)} languages use a substitute cue: {sorted(SUB)}')

df = pd.concat([pd.read_csv(f'{args.results_dir}/{d}/aggregate_summary.csv')
                for d in FAMILIES], ignore_index=True)
pt = df[(df.Type == 'PT') & (df.CT == True)]

# Prompt Gain, one row per (language, model).
d = pt[pt.Method == 'direct'][['Language', 'Model_Full', 'Resource_Tier', 'N_Samples', 'Accuracy']]
n = pt[pt.Method == 'native_prompt'][['Language', 'Model_Full', 'Accuracy']]
m = d.merge(n, on=['Language', 'Model_Full'], suffixes=('_direct', '_native'))
m['gain'] = m.Accuracy_native - m.Accuracy_direct
m['sub'] = m.Language.isin(SUB).astype(int)
m['logN'] = np.log10(m.N_Samples)

lz = m[m.Resource_Tier == 'Low_Zero'].copy()
langs = lz[['Language', 'sub', 'N_Samples']].drop_duplicates()
print(f'\nLow/Zero: {len(langs)} languages, {(langs["sub"] == 0).sum()} translated, '
      f'{(langs["sub"] == 1).sum()} substitute')
print(f'{lz.Model_Full.nunique()} models, {len(lz)} rows')

# The two groups are not the same languages, so report how they differ before
# comparing anything computed on them.
print('\n===== How comparable are the two groups =====')
print(f'{"":26s} {"translated":>12s} {"substitute":>12s}')
for label, col in [('languages', 'n'), ('items, median', 'med'), ('items, min', 'min'),
                   ('items, max', 'max'), ('direct accuracy, mean', 'acc')]:
    vals = []
    for s in (0, 1):
        g = langs[langs['sub'] == s]
        if col == 'n':
            v = len(g)
        elif col == 'med':
            v = g.N_Samples.median()
        elif col == 'min':
            v = g.N_Samples.min()
        elif col == 'max':
            v = g.N_Samples.max()
        else:
            v = lz[lz['sub'] == s].Accuracy_direct.mean()
        vals.append(v)
    print(f'{label:26s} {vals[0]:>12.3f} {vals[1]:>12.3f}')

print('\n===== Prompt Gain, raw =====')
for s, label in [(0, 'translated'), (1, 'substitute')]:
    g = lz[lz['sub'] == s].gain
    print(f'{label:12s} n={len(g):4d}  mean {g.mean():+.4f}  median {g.median():+.4f}  sd {g.std():.4f}')

print('\n===== gain ~ sub, model as random intercept =====')
print(smf.mixedlm('gain ~ sub', lz, groups=lz['Model_Full']).fit().summary().tables[1])

print('\n===== adding log10(test set size) as a control =====')
print(smf.mixedlm('gain ~ sub + logN', lz, groups=lz['Model_Full']).fit().summary().tables[1])

print('\n===== all 101 languages, not just Low/Zero =====')
print(smf.mixedlm('gain ~ sub + logN', m, groups=m['Model_Full']).fit().summary().tables[1])
