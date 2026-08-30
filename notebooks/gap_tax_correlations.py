# Section 4.4. The four correlations that paragraph reports, each of which is
# computed on a different slice of the data:
#
# (a) How similar are the language-level inarticulate gaps of two model families?
#     Largest model per family, mean over the 15 family pairs.
# (b) The same question for the normalized alignment tax.
# (c) Within one family, do the languages that lose most to post-training also
#     have the largest gap? Gap and tax averaged over the family's model sizes.
# (d) Does a language's gap in the base model predict its gap after post-training?
#     One correlation over every (language, size) pair of every family.
#
# (a), (b) and (c) drop languages whose base accuracy is at or below chance,
# because the normalized tax divides by Acc_base - 0.5. (a) and (b) drop them per
# model; (c) drops a language from a family if it is at or below chance at any
# size of that family, so the sizes being averaged cover the same languages.
# (d) involves no tax and drops nothing.
import argparse
import itertools
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts', 'paper'))
from common import FAMILIES, LARGEST

ap = argparse.ArgumentParser()
ap.add_argument('--results_dir', default='results')
args = ap.parse_args()

RAW = {f: pd.read_csv(f'{args.results_dir}/{f}/aggregate_summary.csv') for f in FAMILIES}
PUBLISHED = {'gap_pairwise': 0.412, 'tax_pairwise': 0.206, 'base_predicts_pt': 0.603,
             'within': {'gemma3': -0.497, 'gemma4': -0.582, 'llama': -0.531,
                        'qwen3': -0.114, 'qwen35': +0.012, 'tinyaya': -0.258}}


def accuracy(family, variant, chat_template, method, index, largest=False):
    d = RAW[family]
    d = d[(d.Type == variant) & (d.CT == chat_template) & (d.Method == method)]
    if largest:
        d = d[d.Model_Full.str.contains(LARGEST[family], case=False)]
    return d.set_index(index).Accuracy


def mean_pairwise(series_per_family, mask=None):
    """Spearman between every pair of families, averaged over the 15 pairs."""
    rhos = []
    for a, b in itertools.combinations(series_per_family, 2):
        x = pd.concat([series_per_family[a], series_per_family[b]], axis=1)
        if mask is not None:
            x = x[mask[a] & mask[b]]
        x = x.dropna()
        rhos.append(spearmanr(x.iloc[:, 0], x.iloc[:, 1]).statistic)
    return float(np.mean(rhos))


def check(label, got, expected, places=3):
    mark = 'ok  ' if abs(got - expected) < 0.5 * 10 ** -places else 'FAIL'
    print(f'  [{mark}] {label:44} {got:+.3f}   paper {expected:+.3f}')
    return mark == 'FAIL'


failures = 0

# (a) and (b): largest model per family, languages above chance for that model.
gap, tax, above = {}, {}, {}
for f in FAMILIES:
    base = accuracy(f, 'base', False, 'direct', 'Language', largest=True)
    pt_direct = accuracy(f, 'PT', True, 'direct', 'Language', largest=True)
    pt_meta = accuracy(f, 'PT', True, 'meta', 'Language', largest=True)
    gap[f] = pt_direct - pt_meta
    tax[f] = ((base - pt_direct) / (base - 0.5)).where(base > 0.5)
    above[f] = base > 0.5

print('Cross-family agreement, largest model of each family')
failures += check('inarticulate gap, mean over 15 family pairs',
                  mean_pairwise(gap, above), PUBLISHED['gap_pairwise'])
failures += check('normalized tax, mean over 15 family pairs',
                  mean_pairwise(tax), PUBLISHED['tax_pairwise'])

# (c): within a family, gap against tax, both averaged over the family's sizes,
# on the languages that stay above chance at every size.
print('\nWithin family: gap against normalized tax, averaged over model sizes')
for f in FAMILIES:
    base = accuracy(f, 'base', False, 'direct', ['Language', 'Size'])
    pt_direct = accuracy(f, 'PT', True, 'direct', ['Language', 'Size'])
    pt_meta = accuracy(f, 'PT', True, 'meta', ['Language', 'Size'])
    shared = base.index.intersection(pt_direct.index)
    base, pt_direct, pt_meta = base[shared], pt_direct[shared], pt_meta[shared]
    at_chance = {lang for lang, _ in base.index[base <= 0.5]}
    keep = [i for i in shared if i[0] not in at_chance]
    g = (pt_direct - pt_meta)[keep].groupby('Language').mean()
    t = ((base - pt_direct) / (base - 0.5))[keep].groupby('Language').mean()
    x = pd.concat([g, t], axis=1).dropna()
    rho, p = spearmanr(x.iloc[:, 0], x.iloc[:, 1])
    failures += check(f'{f:8} (n={len(x)} languages, p={p:.3f})', rho, PUBLISHED['within'][f])

# (d): base gap against post-trained gap, every (language, size) pair pooled.
rows = []
for f in FAMILIES:
    b_direct = accuracy(f, 'base', False, 'direct', ['Language', 'Size'])
    b_meta = accuracy(f, 'base', False, 'meta', ['Language', 'Size'])
    p_direct = accuracy(f, 'PT', True, 'direct', ['Language', 'Size'])
    p_meta = accuracy(f, 'PT', True, 'meta', ['Language', 'Size'])
    shared = b_direct.index.intersection(p_direct.index)
    rows.append(pd.DataFrame({'base_gap': (b_direct - b_meta)[shared],
                              'pt_gap': (p_direct - p_meta)[shared]}))
pooled = pd.concat(rows).dropna()
rho, p = spearmanr(pooled.base_gap, pooled.pt_gap)
print(f'\nBase gap against post-trained gap, all six families pooled')
failures += check(f'{len(pooled)} (language, size) pairs, p={p:.1e}', rho,
                  PUBLISHED['base_predicts_pt'])

print(f"\n{'all values reproduce' if not failures else str(failures) + ' value(s) differ'}")
sys.exit(1 if failures else 0)
