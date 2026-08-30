# Is the substitute-cue effect an artefact of one modelling choice? This sweeps
# 48 specifications -- 4 model sets, 2 language ranges, 3 ways of controlling for
# test-set size, 2 random-intercept groupings -- and reports the sign, size and
# significance of the substitute-cue coefficient in every one. Appendix D.6
# quotes the range this produces.
import argparse, json, warnings
import numpy as np, pandas as pd
import statsmodels.formula.api as smf

warnings.filterwarnings('ignore')

ap = argparse.ArgumentParser()
ap.add_argument('--results_dir', default='results')
ap.add_argument('--substitute_list', default='data/substitute_cue_languages.json')
args = ap.parse_args()

SUB = set(json.load(open(args.substitute_list)))
df = pd.concat([pd.read_csv(f'{args.results_dir}/{d}/aggregate_summary.csv') for d in
                ['gemma3', 'gemma4', 'llama', 'qwen3', 'qwen35', 'tinyaya']], ignore_index=True)


def build(selection):
    p = df[selection]
    d = p[p.Method == 'direct'][['Language', 'Model_Full', 'Model_Family',
                                 'Resource_Tier', 'N_Samples', 'Accuracy']]
    n = p[p.Method == 'native_prompt'][['Language', 'Model_Full', 'Accuracy']]
    m = d.merge(n, on=['Language', 'Model_Full'], suffixes=('_direct', '_native'))
    m['gain'] = m.Accuracy_native - m.Accuracy_direct
    m['sub'] = m.Language.isin(SUB).astype(int)
    m['logN'] = np.log10(m.N_Samples)
    m['N'] = m.N_Samples
    return m


MODEL_SETS = {
    'post-trained, chat template': (df.Type == 'PT') & (df.CT == True),
    'post-trained, either way': (df.Type == 'PT'),
    'pretrained': (df.Type == 'base'),
    'every variant': df.Language.notna(),
}

rows = []
for set_name, selection in MODEL_SETS.items():
    m = build(selection)
    for tier, tier_name in [('Low_Zero', 'Low/Zero only'), (None, 'all 101 languages')]:
        s = m if tier is None else m[m.Resource_Tier == tier]
        if not len(s):
            continue
        for control, control_name in [('logN', 'log10(items)'), ('N', 'items'), (None, 'none')]:
            formula = 'gain ~ sub' + (f' + {control}' if control else '')
            for group, group_name in [('Model_Full', 'by model'), ('Model_Family', 'by family')]:
                try:
                    r = smf.mixedlm(formula, s, groups=s[group]).fit()
                except Exception:
                    continue
                rows.append(dict(models=set_name, languages=tier_name, control=control_name,
                                 grouping=group_name, n=len(s), beta=r.params['sub'],
                                 p_sub=r.pvalues['sub'],
                                 p_control=(r.pvalues[control] if control else np.nan)))

t = pd.DataFrame(rows)
print(f'specifications run: {len(t)}')
print(f'substitute-cue coefficient negative in: {(t.beta < 0).sum()} of {len(t)}')
print(f'coefficient range: {t.beta.min():+.4f} to {t.beta.max():+.4f}')
print(f'significant at p < 0.001 in: {(t.p_sub < 0.001).sum()} of {len(t)}')
print(f'largest p for the coefficient: {t.p_sub.max():.4f}')
c = t.dropna(subset=['p_control'])
print(f'test-set size significant at p < 0.05 in: {(c.p_control < 0.05).sum()} of {len(c)}')
print(f'its p ranges {c.p_control.min():.3f} to {c.p_control.max():.3f}')

print('\nEvery specification, sorted by coefficient:')
print(t.sort_values('beta').to_string(
    index=False, formatters={'beta': '{:+.4f}'.format, 'p_sub': '{:.4f}'.format,
                             'p_control': '{:.3f}'.format}))
