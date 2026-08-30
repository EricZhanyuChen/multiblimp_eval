# Reproducing the figures and tables in the paper

Every script here regenerates one group of numbers that appears in the paper and
checks the result against the values printed in the PDF.

Inputs are the released result files:

- `results/<family>/aggregate_summary.csv` — accuracy per (language, model, method)
- `data/items.parquet` + `data/runs_<family>.parquet` — per-item records
- `data/lang2size.json` — Common Crawl token counts, used for the resource tiers

## Conventions used throughout

- `Type='base'` is the pretrained model, evaluated without a chat template.
  `Type='PT'` is the post-trained model, evaluated with the chat template
  (`CT=True`). The paper reports this pairing everywhere.
- **Alignment tax** `Acc_base - Acc_PT`.
- **Normalized tax** `(Acc_base - Acc_PT) / (Acc_base - 0.5)`.
- **Inarticulate gap** `Acc_Direct(PT) - Acc_Meta(PT)`.
- **Prompt Gain** `Acc_Native(PT) - Acc_Direct(PT)`.
- Tier means are unweighted means over the languages in the tier.

## Language exclusion for the normalized tax

The normalized tax divides by `Acc_base - 0.5`, so languages at or below chance
are excluded. The two normalized-tax figures apply this on different sets:

- **Figure 2** compares Gemma 3 across model sizes, so it uses one set of
  languages for all four sizes: a language is dropped if its base accuracy is at
  or below 0.5 at any size, leaving 89 of 101.
- **Figure 3** compares the largest model of each family, so it applies the rule
  per model: a language is dropped if that model's own base accuracy is at or
  below 0.5, leaving 91-93 depending on the family.

Both rules live in `common.py` as `common_set` and `above_chance`.
