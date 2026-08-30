# Pulls out the flipped items quoted in Section 4.6: the same minimal pair judged
# correctly by the pretrained model and incorrectly by the post-trained one.
#
# Items are joined to the MultiBLiMP release on (Language, Doc_ID), where Doc_ID
# is the zero-based row index of that language's data.tsv. Verified on German:
# Doc_ID covers 0..N-1 exactly once; Wrong_Word equals the TSV's swap_head for
# 100% of items; Correct_Word equals either the verb or the cop column for 100%.
import argparse
import pandas as pd, pyarrow.parquet as pq
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts', 'paper'))
from common import load_items

MODEL_BASE = 'google_gemma-4-31B'
MODEL_PT = 'google_gemma-4-31B-it'

ap = argparse.ArgumentParser()
ap.add_argument('languages', nargs='*', default=['deu'])
ap.add_argument('--results_dir', default='results')
ap.add_argument('--multiblimp_dir', default='data/multiblimp',
                help='directory of per-language data.tsv files from the MultiBLiMP release')
ap.add_argument('--out_dir', default='.')
args = ap.parse_args()

cols = ['Language', 'Model_Full', 'Type', 'CT', 'Method', 'Doc_ID', 'Phenomenon',
        'Grammatical_Feature', 'Ungrammatical_Feature', 'Correct_Word', 'Wrong_Word',
        'Acc', 'LogProb_Correct', 'LogProb_Wrong', 'Resource_Tier']

d = load_items('gemma4', args.results_dir, columns=cols)
part = [d[d.Language.isin(args.languages) & (d.Method == 'direct') &
          (((d.Model_Full == MODEL_BASE) & (d.Type == 'base') & (d.CT == False)) |
           ((d.Model_Full == MODEL_PT) & (d.Type == 'PT') & (d.CT == True)))]]

p = pd.concat(part)
base = p[p.Type == 'base'].set_index(['Language', 'Doc_ID'])
post = p[p.Type == 'PT'].set_index(['Language', 'Doc_ID'])
joined = base.join(post[['Acc', 'LogProb_Correct', 'LogProb_Wrong']], rsuffix='_pt', how='inner')
print(f'{len(joined)} items paired')

for lang in args.languages:
    g = joined.loc[lang]
    lost = g[(g.Acc == 1) & (g.Acc_pt == 0)]
    print(f'{lang}: {len(g)} items, {len(lost)} correct as base and wrong after '
          f'post-training ({len(lost) / len(g) * 100:.1f}%)')
    tsv = (pd.read_csv(f'{args.multiblimp_dir}/{lang}.tsv', sep='\t')
             .reset_index().rename(columns={'index': 'Doc_ID'}))
    out = lost.reset_index().merge(tsv[['Doc_ID', 'sen', 'wrong_sen']], on='Doc_ID')
    path = f'{args.out_dir}/lost_{lang}.csv'
    out.to_csv(path, index=False)
    print(f'  written to {path}')
