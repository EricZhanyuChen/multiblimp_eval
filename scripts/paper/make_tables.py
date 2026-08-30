"""Recompute every table in the paper and print the numbers.

The tables in the paper carry heatmap colours that are not reproduced here;
this script prints the values that go into the cells, which is what the
verification compares.
"""
import argparse
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm

from common import (FAMILIES, LARGEST, METHODS, SIZE_ORDER, TIERS, gap, load,
                    load_items)

TIER_COLUMNS = ["Low_Zero", "Mid", "High", "Super_High"]


def table1(results_dir):
    """Average accuracy by method and variant, largest model per family."""
    rows = []
    for family in FAMILIES:
        d = load(family, results_dir)
        d = d[d.Model_Full.str.contains(LARGEST[family], case=False)]
        for variant in ["base", "PT"]:
            s = d[d.Type == variant]
            for method in METHODS:
                a = s[s.Method == method].Accuracy * 100
                rows.append((family, variant, method, a.mean(), a.std(ddof=1)))
    t = pd.DataFrame(rows, columns=["family", "variant", "method", "mean", "std"])
    avg = t.groupby(["variant", "method"])["mean"].mean().reset_index()
    avg.insert(0, "family", "Average")
    avg["std"] = np.nan
    return pd.concat([t, avg], ignore_index=True)


def table2(results_dir):
    """Direct accuracy by resource tier, largest model per family."""
    rows = []
    for family in FAMILIES:
        d = load(family, results_dir)
        d = d[(d.Method == "direct") & d.Model_Full.str.contains(LARGEST[family], case=False)]
        for variant in ["base", "PT"]:
            s = d[d.Type == variant]
            for tier in TIER_COLUMNS:
                a = s[s.Resource_Tier == tier].Accuracy * 100
                rows.append((family, variant, tier, a.mean(), a.std(ddof=1)))
    return pd.DataFrame(rows, columns=["family", "variant", "tier", "mean", "std"])


def table3(results_dir):
    """Test-set size per language: the number of distinct items, not records."""
    x = load_items("gemma3", results_dir,
                   columns=["Language", "Doc_ID", "Resource_Tier"])
    return (x.drop_duplicates(subset=["Language", "Doc_ID"])
              .groupby(["Resource_Tier", "Language"]).size()
              .reset_index(name="N"))


def table4(results_dir):
    """Accuracy by method for every model variant."""
    rows = []
    for family in FAMILIES:
        d = load(family, results_dir)
        for variant in ["base", "PT"]:
            s = d[d.Type == variant]
            for size in s.Size.unique():
                for method in METHODS:
                    a = s[(s.Size == size) & (s.Method == method)].Accuracy * 100
                    rows.append((family, size, variant, method, a.mean()))
    return pd.DataFrame(rows, columns=["family", "size", "variant", "method", "mean"])


def appendix_cc_regression(results_dir, lang2size="data/lang2size.json"):
    """Within-family OLS of base accuracy on log Common Crawl size and model size."""
    counts = json.load(open(lang2size))
    frames = [pd.read_csv(f"{results_dir}/{f}/aggregate_summary.csv") for f in FAMILIES]
    a = pd.concat(frames)
    a = a[(a.Method == "direct") & (a.Type == "base")].copy()
    a["cc"] = a.Language.map(
        lambda x: np.log10(counts[x]) if x in counts and counts[x] > 0 else np.nan)
    a = a.dropna(subset=["cc"])
    rows = []
    for family, sizes in SIZE_ORDER.items():
        g = a[a.Model_Family == family].copy()
        g["size_order"] = g.Size.map({s: i for i, s in enumerate(sizes)})
        fit = sm.OLS(g.Accuracy, sm.add_constant(g[["cc", "size_order"]])).fit()
        rows.append((family, len(g), fit.params["cc"], fit.pvalues["cc"], fit.rsquared))
    return pd.DataFrame(rows, columns=["family", "N", "beta_cc", "p", "r2"])


def appendix_delta_by_tier(results_dir):
    """Percentiles of the per-item log-probability difference, Gemma 3 27B base.

    The last column counts items separated by AT MOST one natural-log unit.
    The stored log probabilities are bfloat16-rounded, so 4,510 items sit exactly
    at a difference of 1.0 and the choice of boundary doubles or halves the count.
    """
    cols = ["Type", "CT", "Method", "Model_Full", "Resource_Tier",
            "LogProb_Correct", "LogProb_Wrong"]
    x = load_items("gemma3", results_dir, columns=cols)
    x = x[(x.Method == "direct") & (x.Type == "base") & x.Model_Full.str.contains("27b")]
    d = x.LogProb_Correct - x.LogProb_Wrong
    rows = []
    for tier in TIERS:
        v = d[x.Resource_Tier == tier]
        p10, p25, p50, p75, p90 = np.percentile(v, [10, 25, 50, 75, 90])
        rows.append((tier, len(v), p10, p25, p50, p75, p90, (v.abs() <= 1).mean() * 100))
    return pd.DataFrame(rows, columns=["tier", "items", "p10", "p25", "median",
                                       "p75", "p90", "near_tie"])


def appendix_raw_tax(results_dir):
    """Alignment tax in raw percentage points, largest model per family.
    No languages are excluded here, unlike the normalized tax."""
    rows = []
    for family in FAMILIES:
        d = load(family, results_dir)
        d = d[(d.Method == "direct") & d.Model_Full.str.contains(LARGEST[family], case=False)]
        b = d[d.Type == "base"][["Language", "Resource_Tier", "Accuracy"]]
        p = d[d.Type == "PT"][["Language", "Accuracy"]]
        m = b.rename(columns={"Accuracy": "base"}).merge(
            p.rename(columns={"Accuracy": "pt"}), on="Language")
        m["raw"] = (m.base - m.pt) * 100
        rows.append([family] + [m[m.Resource_Tier == t].raw.mean() for t in TIERS] + [m.raw.mean()])
    return pd.DataFrame(rows, columns=["family"] + TIERS + ["all"])


def appendix_tier_gap(results_dir):
    """Inarticulate gap by tier, largest model per family."""
    rows = []
    for family in FAMILIES:
        g = gap(load(family, results_dir))
        g = g[g.Model_Full.str.contains(LARGEST[family], case=False)]
        rows.append([family] + [g[g.Resource_Tier == t].gap.mean() for t in TIERS])
    return pd.DataFrame(rows, columns=["family"] + TIERS)


def appendix_base_pt_gap(results_dir):
    """Inarticulate gap by tier for every model variant, in percentage points."""
    rows = []
    for family in FAMILIES:
        d = load(family, results_dir)
        for variant in ["base", "PT"]:
            g = gap(d, variant=variant)
            for size in g.Size.unique():
                s = g[g.Size == size]
                rows.append([family, size, variant] +
                            [s[s.Resource_Tier == t].gap.mean() * 100 for t in TIER_COLUMNS])
    return pd.DataFrame(rows, columns=["family", "size", "variant"] + TIER_COLUMNS)


NEEDS_LANG2SIZE = {"appendix_cc_regression"}

BUILDERS = {
    "table1": table1, "table2": table2, "table3": table3, "table4": table4,
    "appendix_cc_regression": appendix_cc_regression,
    "appendix_delta_by_tier": appendix_delta_by_tier,
    "appendix_raw_tax": appendix_raw_tax,
    "appendix_tier_gap": appendix_tier_gap,
    "appendix_base_pt_gap": appendix_base_pt_gap,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--out_dir", default=None, help="write each table as a CSV here")
    ap.add_argument("--lang2size", default="data/lang2size.json")
    ap.add_argument("--only", nargs="*", default=list(BUILDERS))
    args = ap.parse_args()
    for name in args.only:
        builder = BUILDERS[name]
        t = (builder(args.results_dir, args.lang2size) if name in NEEDS_LANG2SIZE
             else builder(args.results_dir))
        print(f"\n===== {name} =====")
        print(t.to_string(index=False))
        if args.out_dir:
            t.to_csv(f"{args.out_dir}/{name}.csv", index=False)


if __name__ == "__main__":
    main()
