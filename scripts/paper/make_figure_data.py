"""Regenerate the data files behind every pgfplots figure in the paper.

Writes to paper/figures/data/*.dat and prints the coordinates that are inlined
in the two cross-family bar charts.
"""
import argparse
import numpy as np
import pandas as pd

from common import (FAMILIES, LARGEST, TIERS, above_chance, common_set, gap, load,
                    load_items, normalized_tax)

GEMMA3_SIZES = ["1B", "4B", "12B", "27B"]
MARGIN_BINS = [0, 1, 2, 3, 4, 6, 8, 12, 20, 100]


def bootstrap_ci(values, n=10000, seed=0):
    """Percentile interval over languages, as the captions of Figures 2 and 5 state."""
    rng = np.random.default_rng(seed)
    v = np.asarray(values, dtype=float)
    draws = rng.choice(v, size=(n, v.size), replace=True).mean(axis=1)
    return np.percentile(draws, 2.5), np.percentile(draws, 97.5)


def wilson(k, n, z=1.96):
    """Interval on a proportion, used for the bands in Figure 8."""
    ph, den = k / n, 1 + z * z / n
    centre = (ph + z * z / (2 * n)) / den
    half = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return centre - half, centre + half


def write(path, df, out_dir):
    df.to_csv(f"{out_dir}/{path}", sep=" ", index=False)
    return f"{out_dir}/{path}"


def figure1_and_2(out_dir, results_dir):
    """Base against post-trained accuracy for Gemma 3, and the tier curves."""
    d = load("gemma3", results_dir)
    m = d[d.Method == "direct"]
    b = m[m.Type == "base"][["Language", "Size", "Resource_Tier", "Accuracy"]]
    p = m[m.Type == "PT"][["Language", "Size", "Accuracy"]]
    pairs = b.rename(columns={"Accuracy": "base"}).merge(
        p.rename(columns={"Accuracy": "pt"}), on=["Language", "Size"])

    for tier in TIERS:
        g = pairs[pairs.Resource_Tier == tier]
        write(f"pt_vs_it_gemma3_{tier}.dat",
              pd.DataFrame({"x": g.base.round(4), "y": g.pt.round(4)}), out_dir)

    pairs = pairs.assign(tax=normalized_tax(pairs))
    kept, dropped = common_set(pairs)
    for tier in TIERS:
        rows = []
        for i, size in enumerate(GEMMA3_SIZES, start=1):
            v = kept[(kept.Resource_Tier == tier) & (kept.Size == size)].tax * 100
            lo, hi = bootstrap_ci(v)
            rows.append((i, v.mean(), lo, hi))
        write(f"tax_by_tier_gemma3_{tier}.dat",
              pd.DataFrame(rows, columns=["size", "mean_tax", "lo", "hi"]).round(2), out_dir)
    return len(dropped)


def figure4_and_5(out_dir, results_dir):
    """Direct against Meta accuracy for Gemma 3, and the tier curves."""
    d = load("gemma3", results_dir)
    g = gap(d)
    for tier in TIERS:
        s = g[g.Resource_Tier == tier]
        write(f"inarticulate_gemma3_{tier}.dat",
              pd.DataFrame({"x": s.a.round(4), "y": s.b.round(4)}), out_dir)
    for tier in TIERS:
        rows = []
        for i, size in enumerate(GEMMA3_SIZES, start=1):
            v = g[(g.Resource_Tier == tier) & (g.Size == size)].gap
            lo, hi = bootstrap_ci(v)
            rows.append((i, v.mean(), lo, hi))
        write(f"gap_by_tier_gemma3_{tier}.dat",
              pd.DataFrame(rows, columns=["size", "mean_gap", "lo", "hi"]).round(4), out_dir)


def figure3_and_6(results_dir):
    """The two cross-family bar charts. Their coordinates sit inline in the
    .tex files, so this prints them rather than writing a .dat."""
    tax, gaps = {}, {}
    for family in FAMILIES:
        d = load(family, results_dir)
        m = d[d.Method == "direct"]
        b = m[m.Type == "base"][["Language", "Model_Full", "Size", "Accuracy"]]
        p = m[m.Type == "PT"][["Language", "Size", "Accuracy"]]
        pairs = b.rename(columns={"Accuracy": "base"}).merge(
            p.rename(columns={"Accuracy": "pt"}), on=["Language", "Size"])
        big = pairs[pairs.Model_Full.str.contains(LARGEST[family], case=False)]
        tax[family] = (normalized_tax(above_chance(big)) * 100).mean()
        g = gap(d)
        gaps[family] = g[g.Model_Full.str.contains(LARGEST[family], case=False)].gap.mean()
    return tax, gaps


def figure8(out_dir, results_dir):
    """Loss rate against base-model margin, Gemma 4 31B."""
    cols = ["Language", "Doc_ID", "Type", "CT", "Method", "Model_Full", "Acc",
            "Resource_Tier", "LogProb_Correct", "LogProb_Wrong"]
    x = load_items("gemma4", results_dir, columns=cols)
    x = x[(x.Method == "direct") & (x.Model_Full.str.contains("31B", case=False))]
    b = x[x.Type == "base"].copy()
    b["margin"] = b.LogProb_Correct - b.LogProb_Wrong
    p = x[(x.Type == "PT") & x.CT][["Language", "Doc_ID", "Acc"]].rename(columns={"Acc": "acc_pt"})
    m = b.merge(p, on=["Language", "Doc_ID"])
    kept = m[m.Acc == 1].copy()
    kept["lost"] = (kept.acc_pt == 0).astype(int)
    kept["bin"] = pd.cut(kept.margin, bins=MARGIN_BINS, right=True)
    for tier in TIERS:
        rows = []
        for i, interval in enumerate(kept.bin.cat.categories, start=1):
            s = kept[(kept.bin == interval) & (kept.Resource_Tier == tier)]
            lo, hi = wilson(int(s.lost.sum()), len(s))
            rows.append((i, s.lost.mean() * 100, lo * 100, hi * 100, len(s)))
        write(f"loss_by_margin_gemma4_{tier}.dat",
              pd.DataFrame(rows, columns=["bin", "rate", "lo", "hi", "n"]).round(2), out_dir)


def appendix_delta_acc(out_dir, results_dir):
    """Accuracy against the mean log-probability difference, Gemma 3 27B base."""
    cols = ["Language", "Type", "CT", "Method", "Model_Full", "Acc",
            "Resource_Tier", "LogProb_Correct", "LogProb_Wrong"]
    x = load_items("gemma3", results_dir, columns=cols)
    x = x[(x.Method == "direct") & (x.Type == "base") & x.Model_Full.str.contains("27b")]
    x = x.assign(delta=x.LogProb_Correct - x.LogProb_Wrong)
    agg = x.groupby(["Language", "Resource_Tier"]).agg(
        acc=("Acc", "mean"), delta=("delta", "mean")).reset_index()
    agg["acc"] *= 100
    for tier in TIERS:
        s = agg[agg.Resource_Tier == tier]
        write(f"delta_acc_gemma3_{tier}.dat",
              pd.DataFrame({"acc": s.acc.round(3), "delta": s.delta.round(3)}), out_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--out_dir", default="paper/figures/data")
    args = ap.parse_args()

    dropped = figure1_and_2(args.out_dir, args.results_dir)
    print(f"Figures 1 and 2 written; {dropped} languages excluded from the tax curves")
    figure4_and_5(args.out_dir, args.results_dir)
    print("Figures 4 and 5 written")
    figure8(args.out_dir, args.results_dir)
    print("Figure 8 written")
    appendix_delta_acc(args.out_dir, args.results_dir)
    print("Appendix log-probability figure written")

    tax, gaps = figure3_and_6(args.results_dir)
    print("\nFigure 3, normalized tax of the largest model per family (%):")
    for family in FAMILIES:
        print(f"  {family:9s} {tax[family]:5.1f}")
    print("Figure 6, inarticulate gap of the largest model per family:")
    for family in FAMILIES:
        print(f"  {family:9s} {gaps[family]:6.3f}")


if __name__ == "__main__":
    main()
