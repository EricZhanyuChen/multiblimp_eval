# Checks on substitute_native_cues.py, all reported in Appendix D.6.
#
# (a) The two groups differ by 20 points in direct accuracy (0.684 against
#     0.486), and the substitute-cue group sits close to the 50% chance line.
#     Prompt Gain has little room to move near chance, which could by itself
#     explain a lower gain there. Adding direct accuracy as a control shows
#     whether the substitute-cue coefficient survives.
# (b) The random-intercept variance of the mixed model converges to zero, so the
#     model is ordinary least squares. This cross-checks it against OLS with
#     standard errors clustered by model.
# (c) Model by model: in how many of the 23 is the substitute-cue gain lower.
import argparse, json, warnings
import numpy as np, pandas as pd
import statsmodels.formula.api as smf

warnings.filterwarnings('ignore')
FAMILIES = ['gemma3', 'gemma4', 'llama', 'qwen3', 'qwen35', 'tinyaya']

ap = argparse.ArgumentParser()
ap.add_argument('--results_dir', default='results')
ap.add_argument('--substitute_list', default='data/substitute_cue_languages.json')
args = ap.parse_args()

SUB = set(json.load(open(args.substitute_list)))
df = pd.concat([pd.read_csv(f'{args.results_dir}/{d}/aggregate_summary.csv')
                for d in FAMILIES], ignore_index=True)
pt = df[(df.Type == 'PT') & (df.CT == True)]
d = pt[pt.Method == 'direct'][['Language', 'Model_Full', 'Resource_Tier', 'N_Samples', 'Accuracy']]
n = pt[pt.Method == 'native_prompt'][['Language', 'Model_Full', 'Accuracy']]
m = d.merge(n, on=['Language', 'Model_Full'], suffixes=('_direct', '_native'))
m['gain'] = m.Accuracy_native - m.Accuracy_direct
m['sub'] = m.Language.isin(SUB).astype(int)
m['logN'] = np.log10(m.N_Samples)
lz = m[m.Resource_Tier == 'Low_Zero'].copy()


def cells(res, names):
    out = []
    for name in names:
        out.append(f'{res.params[name]:+.4f} (p={res.pvalues[name]:.3f})'
                   if name in res.params.index else '--')
    return out


print('===== (a) adding controls one at a time, Low/Zero, outcome = Prompt Gain =====')
print(f'{"specification":40s} {"substitute cue":>22s} {"log10(items)":>22s} {"direct accuracy":>22s}')
for label, formula in [('OLS: gain ~ sub', 'gain ~ sub'),
                       ('+ log10(items)', 'gain ~ sub + logN'),
                       ('+ direct accuracy', 'gain ~ sub + logN + Accuracy_direct'),
                       ('direct accuracy only', 'gain ~ sub + Accuracy_direct')]:
    r = smf.ols(formula, lz).fit(cov_type='cluster', cov_kwds={'groups': lz['Model_Full']})
    c = cells(r, ['sub', 'logN', 'Accuracy_direct'])
    print(f'{label:40s} {c[0]:>22s} {c[1]:>22s} {c[2]:>22s}')
print('\n(standard errors clustered by model, 23 models)')

print('\n===== (b) mixed model against cluster-robust OLS, same specification =====')
mix = smf.mixedlm('gain ~ sub + logN', lz, groups=lz['Model_Full']).fit()
ols = smf.ols('gain ~ sub + logN', lz).fit(cov_type='cluster', cov_kwds={'groups': lz['Model_Full']})
print(f'{"":22s} {"coefficient":>12s} {"std error":>11s} {"p":>8s}')
print(f'{"mixed model":22s} {mix.params["sub"]:>12.4f} {mix.bse["sub"]:>11.4f} {mix.pvalues["sub"]:>8.4f}')
print(f'{"cluster-robust OLS":22s} {ols.params["sub"]:>12.4f} {ols.bse["sub"]:>11.4f} {ols.pvalues["sub"]:>8.4f}')
print(f'random-intercept variance = {mix.cov_re.iloc[0, 0]:.6f} '
      f'(a value of zero means there is no random effect left)')

print('\n===== (c) per model: is the substitute-cue Prompt Gain lower =====')
g = lz.groupby(['Model_Full', 'sub'])['gain'].mean().unstack()
g.columns = ['translated', 'substitute']
g['difference'] = g['substitute'] - g['translated']
print(f'models where the substitute-cue gain is lower: {(g["difference"] < 0).sum()} of {len(g)}')
print(f'difference: median {g["difference"].median():+.4f}, '
      f'min {g["difference"].min():+.4f}, max {g["difference"].max():+.4f}')

print('\n===== (d) restricted to comparable ranges of direct accuracy =====')
lang = lz.groupby(['Language', 'sub'])[['Accuracy_direct', 'N_Samples']].mean().reset_index()
for lo, hi in [(0.0, 0.6), (0.6, 1.01)]:
    keep = lang[(lang.Accuracy_direct >= lo) & (lang.Accuracy_direct < hi)]
    s = lz[lz.Language.isin(keep.Language)]
    a, b = s[s['sub'] == 0], s[s['sub'] == 1]
    print(f'direct accuracy {lo:.1f}-{hi:.1f}  '
          f'languages {keep[keep["sub"] == 0].shape[0]:>3d} translated / '
          f'{keep[keep["sub"] == 1].shape[0]:<3d} substitute'
          f'  mean Prompt Gain {a.gain.mean():+.4f} / {b.gain.mean():+.4f}'
          f'  (rows {len(a)} / {len(b)})')
