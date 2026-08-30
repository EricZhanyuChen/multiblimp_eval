"""Shared definitions for reproducing the numbers in the paper.

Every quantity the paper reports is built from `aggregate_summary.csv`, which
holds one accuracy per (language, model variant, evaluation method), or from
the per-item records, loaded by `load_items` below.
"""
import os

import pandas as pd

FAMILIES = ["gemma3", "gemma4", "llama", "qwen3", "qwen35", "tinyaya"]

# Tier order used on every axis and in every table in the paper.
TIERS = ["Super_High", "High", "Mid", "Low_Zero"]

METHODS = ["direct", "meta", "native_prompt", "prompt"]

# The largest model of each family, as reported in Table 1, Table 2, Figures 3
# and 6, and Appendix D.3 and D.5. Values are substrings of `Model_Full`.
LARGEST = {
    "gemma3": "27b", "gemma4": "31B", "llama": "8B",
    "qwen3": "30B-A3B", "qwen35": "35B-A3B", "tinyaya": "tiny-aya",
}

# Model sizes in ascending parameter count, per family. Appendix D.1 regresses
# on the position in this list.
SIZE_ORDER = {
    "Gemma3": ["1B", "4B", "12B", "27B"],
    "Gemma4": ["E2B", "E4B", "26B-A4B", "31B"],
    "Llama3.1": ["8B"],
    "Llama3.2": ["1B", "3B"],
    "Qwen3": ["0.6B", "1.7B", "4B", "8B", "14B", "30B-A3B"],
    "Qwen3.5": ["0.8B", "2B", "4B", "9B", "35B-A3B"],
    "TinyAya": ["3.35B"],
}


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR = os.path.join(REPO_ROOT, "data")


def load_items(family, results_dir="results", data_dir=None, columns=None):
    """Per-item records for one family, with the columns `columns` names.

    Two layouts hold the same content. `<results_dir>/<family>/samples_summary.parquet`
    is what `generate_summary_table.py` writes and carries every column on every
    record. The released layout splits it: `<data_dir>/items.parquet` holds each
    item's properties once for all six families, `<data_dir>/runs_<family>.parquet`
    holds one record per (item, model variant, method), and `<data_dir>/models.csv`
    maps a model variant to its family, size and base/post-trained type. This
    reads whichever is present, joining the released layout on (Language, Doc_ID)
    for the item properties and on (Model_Full, CT) for the model properties.
    """
    wide = os.path.join(results_dir, family, "samples_summary.parquet")
    if os.path.exists(wide):
        return pd.read_parquet(wide, columns=columns)
    data_dir = data_dir or DATA_DIR

    runs = pd.read_parquet(os.path.join(data_dir, f"runs_{family}.parquet"))
    models = pd.read_csv(os.path.join(data_dir, "models.csv"))
    d = runs.merge(models, on=["Model_Full", "CT"], how="left")

    wanted = list(columns) if columns else None
    missing = [c for c in wanted if c not in d.columns] if wanted else None
    if missing or wanted is None:
        items = pd.read_parquet(os.path.join(data_dir, "items.parquet"),
                                columns=(["Language", "Doc_ID"] + missing) if missing else None)
        d = d.merge(items, on=["Language", "Doc_ID"], how="left")
    return d[wanted] if wanted else d


def load(family, results_dir="results"):
    """Accuracies for one family, restricted to the pairing the paper reports:
    base models without a chat template, post-trained models with one."""
    d = pd.read_csv(f"{results_dir}/{family}/aggregate_summary.csv")
    return d[((d.Type == "base") & (~d.CT)) | ((d.Type == "PT") & d.CT)]


def paired(d, method="direct", keys=("Language", "Size")):
    """One row per language (and size), carrying base and post-trained accuracy
    side by side, for the given evaluation method."""
    m = d[d.Method == method]
    b = m[m.Type == "base"][list(keys) + ["Model_Full", "Resource_Tier", "Accuracy"]]
    p = m[m.Type == "PT"][list(keys) + ["Accuracy"]]
    return b.rename(columns={"Accuracy": "base"}).merge(
        p.rename(columns={"Accuracy": "pt"}), on=list(keys))


def normalized_tax(df):
    """(Acc_base - Acc_PT) / (Acc_base - 0.5), Section 4.3."""
    return (df.base - df.pt) / (df.base - 0.5)


def gap(d, method_a="direct", method_b="meta", variant="PT"):
    """Inarticulate gap, Section 4.4: Direct accuracy minus Meta accuracy."""
    s = d[d.Type == variant]
    a = s[s.Method == method_a][["Language", "Model_Full", "Size", "Resource_Tier", "Accuracy"]]
    b = s[s.Method == method_b][["Language", "Model_Full", "Accuracy"]]
    m = a.rename(columns={"Accuracy": "a"}).merge(
        b.rename(columns={"Accuracy": "b"}), on=["Language", "Model_Full"])
    m["gap"] = m.a - m.b
    return m


def common_set(df):
    """Figure 2's exclusion rule: drop a language entirely if its base accuracy
    is at or below chance at ANY model size, so that the sizes are compared on
    the same languages. The caption reports the 12 languages this removes.
    Figure 3 uses the per-model rule instead -- see `above_chance`."""
    dropped = set(df[df.base <= 0.5].Language)
    return df[~df.Language.isin(dropped)], dropped


def above_chance(df):
    """Figure 3's exclusion rule, stated in Section 4.3: drop a language only
    where this model's own base accuracy is at or below chance."""
    return df[df.base > 0.5]
