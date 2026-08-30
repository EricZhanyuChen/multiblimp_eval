import argparse
import os
import json
import csv
import glob
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm


# ==============================================================
# GLOBAL CONSTANTS: Model family size registries
# ==============================================================

QWEN3_SIZES = {
    "30b-a3b": "30B-A3B",  # longest pattern first to avoid partial matches
    "32b":     "32B",
    "14b":     "14B",      # "14b" before "4b" and "8b" to prevent "14b" matching as "4b"
    "8b":      "8B",
    "4b":      "4B",
    "1.7b":    "1.7B",
    "0.6b":    "0.6B",
}

QWEN35_SIZES = {
    "35b-a3b": "35B-A3B",  # longer pattern before 35b
    "27b":     "27B",
    "9b":      "9B",
    "4b":      "4B",
    "2b":      "2B",
    "0_8b":    "0.8B",
    "0.8b":    "0.8B",
}

GEMMA3_SIZES = {
    "12b": "12B",    # "12b" before "1b" and "2b" to prevent "12b" matching as "1b"
    "27b": "27B",
    "1b":  "1B",
    "4b":  "4B",
}

GEMMA4_SIZES = {
    "26b-a4b": "26B-A4B",  # longest pattern first to avoid partial matches
    "e2b":     "E2B",
    "e4b":     "E4B",
    "31b":     "31B",
}

LLAMA31_SIZES = {
    "8b": "8B",
}

LLAMA32_SIZES = {
    "3b": "3B",
    "1b": "1B",
}

KNOWN_METHODS = ["native_prompt", "direct", "prompt", "meta"]

AGG_FIELDS = [
    "Language", "Model_Full", "Model_Family", "Size", "Type", "CT",
    "Method", "Resource_Tier", "Accuracy", "Acc_Norm", "Acc_Stderr", "N_Samples"
]

SAMPLE_FIELDS = [
    "Language", "Model_Full", "Model_Family", "Size", "Type", "CT", "Method", "Resource_Tier",
    "Doc_ID", "Phenomenon", "Grammatical_Feature", "Ungrammatical_Feature",
    "WO", "Distance", "Num_Attractors", "Has_Attractors",
    "Num_Congruent_Attractors", "Num_Incongruent_Attractors",
    "Agreement_Certainty", "Sample_Weight",
    "Acc", "Acc_Norm", "LogProb_Correct", "LogProb_Wrong",
    "Correct_Word", "Wrong_Word",
]

SAMPLE_SCHEMA = pa.schema([
    pa.field("Language",                   pa.string()),
    pa.field("Model_Full",                 pa.string()),
    pa.field("Model_Family",               pa.string()),
    pa.field("Size",                       pa.string()),
    pa.field("Type",                       pa.string()),
    pa.field("CT",                         pa.bool_()),
    pa.field("Method",                     pa.string()),
    pa.field("Resource_Tier",              pa.string()),
    pa.field("Doc_ID",                     pa.int64()),
    pa.field("Phenomenon",                 pa.string()),
    pa.field("Grammatical_Feature",        pa.string()),
    pa.field("Ungrammatical_Feature",      pa.string()),
    pa.field("WO",                         pa.string()),
    pa.field("Distance",                   pa.int64()),
    pa.field("Num_Attractors",             pa.int64()),
    pa.field("Has_Attractors",             pa.bool_()),
    pa.field("Num_Congruent_Attractors",   pa.int64()),
    pa.field("Num_Incongruent_Attractors", pa.int64()),
    pa.field("Agreement_Certainty",        pa.string()),
    pa.field("Sample_Weight",              pa.float64()),
    pa.field("Acc",                        pa.float64()),
    pa.field("Acc_Norm",                   pa.float64()),
    pa.field("LogProb_Correct",            pa.float64()),
    pa.field("LogProb_Wrong",              pa.float64()),
    pa.field("Correct_Word",               pa.string()),
    pa.field("Wrong_Word",                 pa.string()),
])


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate aggregate CSV + per-sample Parquet from MultiBLiMP results"
    )
    parser.add_argument(
        "--target_dir",
        type=str,
        required=True,
        help="Root directory containing result .json and _samples.jsonl files"
    )
    parser.add_argument(
        "--skip_samples",
        action="store_true",
        help="If set, skip processing _samples.jsonl files (faster, aggregate only)"
    )
    parser.add_argument(
        "--tier_file",
        type=str,
        default="data/lang2size.json",
        help="Path to lang2size.json for resource tier classification"
    )
    return parser.parse_args()


def parse_filename(filename: str, ext: str) -> tuple[str, str, str] | tuple[None, None, None]:
    """
    Parse method, lang, model_name from a result filename.

    `native_prompt` contains an underscore, so the fields cannot be split off at
    fixed positions. The method is matched against KNOWN_METHODS longest-first,
    and the remainder is split into lang + model_name.

    Returns (method, lang, model_name) or (None, None, None) on failure.
    """
    fname = os.path.basename(filename).replace(ext, "").replace("results_", "")

    method = None
    remainder = None
    for m in KNOWN_METHODS:
        if fname.startswith(m + "_"):
            method = m
            remainder = fname[len(m) + 1:]
            break

    if method is None or not remainder:
        return None, None, None

    parts = remainder.split("_")
    if len(parts) < 2:
        return None, None, None

    lang       = parts[0]
    model_name = "_".join(parts[1:])
    return method, lang, model_name


def detect_model_info(model_name: str) -> dict:
    """
    Parse model family, size, and type from a HuggingFace model name string.

    Type follows the convention used throughout: 'base' is the pretrained
    checkpoint, 'PT' the post-trained one.
    """
    model_short = model_name.split("/")[-1]
    m_lower = model_short.lower()

    if "qwen3.5" in m_lower or "qwen3_5" in m_lower:
        family = "Qwen3.5"
        size_map = QWEN35_SIZES
    elif "qwen3" in m_lower:
        family = "Qwen3"
        size_map = QWEN3_SIZES
    elif "gemma-4" in m_lower or "gemma4" in m_lower:
        # "gemma-4" must be checked before "gemma-3" since "4" would match as a substring of "34"
        family = "Gemma4"
        size_map = GEMMA4_SIZES
    elif "gemma-3" in m_lower or "gemma3" in m_lower:
        family = "Gemma3"
        size_map = GEMMA3_SIZES
    elif "llama-3.2" in m_lower or "llama3.2" in m_lower or "llama-3_2" in m_lower:
        family = "Llama3.2"
        size_map = LLAMA32_SIZES
    elif "llama-3.1" in m_lower or "llama3.1" in m_lower or "llama-3_1" in m_lower:
        family = "Llama3.1"
        size_map = LLAMA31_SIZES
    elif "tiny-aya" in m_lower or "tinyaya" in m_lower:
        family = "TinyAya"
        size_map = {}
    else:
        family = "Unknown"
        size_map = {}

    if family == "TinyAya":
        size = "3.35B"
    else:
        size = "Unknown"
        for pattern, label in size_map.items():
            if pattern in m_lower:
                size = label
                break

    # base/PT detection (paper convention: base = pretrained, PT = post-trained)
    # Gemma 4 base models have no suffix (e.g. gemma-4-E2B); post-trained models end in -it
    if "base" in m_lower or "-pt" in m_lower:
        m_type = "base"
    elif family == "Gemma4" and "-it" not in m_lower:
        m_type = "base"
    elif family.startswith("Llama") and "instruct" not in m_lower:
        m_type = "base"
    else:
        m_type = "PT"

    return {
        "family":      family,
        "size":        size,
        "m_type":      m_type,
        "model_short": model_short,
    }


def load_resource_tiers(filepath: str) -> dict:
    """
    Load lang2size.json and convert token counts to resource tier labels.

    Thresholds (token count):
        >= 1e11  -> Super_High
        >= 1e9   -> High
        >= 1e7   -> Mid
        <  1e7   -> Low_Zero
    """
    if not os.path.isfile(filepath):
        print(f"[!] lang2size.json not found: {filepath}")
        print("[!] All languages will be labeled as Low_Zero.")
        return {}

    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            lang2count = json.load(f)
    except Exception as e:
        print(f"[!] Failed to load lang2size.json: {e}")
        return {}

    tiers = {}
    for lang, count in lang2count.items():
        if count >= 1e11:
            tiers[lang] = "Super_High"
        elif count >= 1e9:
            tiers[lang] = "High"
        elif count >= 1e7:
            tiers[lang] = "Mid"
        else:
            tiers[lang] = "Low_Zero"

    print(f"[*] Loaded resource tiers for {len(tiers)} languages.")
    return tiers


def parse_json_file(filepath: str, tiers: dict) -> dict | None:
    """
    Parse one aggregate .json result file into a single summary record.
    """
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as e:
        print(f"[!] Failed to read {os.path.basename(filepath)}: {e}")
        return None

    meta       = data.get("custom_metadata", {})
    lang       = meta.get("lang")
    method     = meta.get("method")
    model_name = meta.get("model_name", "")

    if not lang or not method or not model_name:
        fb_method, fb_lang, fb_model = parse_filename(filepath, ".json")
        method     = method     or fb_method
        lang       = lang       or fb_lang
        model_name = model_name or fb_model

    if not lang or not method or not model_name:
        print(f"[!] Cannot parse metadata from {os.path.basename(filepath)}, skipping.")
        return None

    results = data.get("results", {})
    if not results:
        print(f"[!] No results block in {os.path.basename(filepath)}, skipping.")
        return None

    task_key   = next(iter(results))
    metrics    = results[task_key]
    acc        = float(metrics.get("acc,none")        or metrics.get("acc")        or 0.0)
    acc_norm   = float(metrics.get("acc_norm,none")   or metrics.get("acc_norm")   or 0.0)
    acc_stderr = float(metrics.get("acc_stderr,none") or metrics.get("acc_stderr") or 0.0)
    n_samples  = data.get("n-samples", {}).get(task_key, {}).get("effective", 0)

    # Prefer the filename for detecting the chat template; fall back to metadata
    ct_from_filename = "_ct.json" in os.path.basename(filepath)
    ct_from_meta     = bool(meta.get("apply_chat_template", False))
    ct = ct_from_filename or ct_from_meta

    # Strip the _ct suffix before passing the name on
    if ct_from_filename and model_name.endswith("_ct"):
        model_name = model_name[:-3]

    model_info = detect_model_info(model_name)
    tier       = tiers.get(lang, "Low_Zero")

    return {
        "Language":      lang,
        "Model_Full":    model_info["model_short"],
        "Model_Family":  model_info["family"],
        "Size":          model_info["size"],
        "Type":          model_info["m_type"],
        "CT":            ct,
        "Method":        method,
        "Resource_Tier": tier,
        "Accuracy":      round(acc, 4),
        "Acc_Norm":      round(acc_norm, 4),
        "Acc_Stderr":    round(acc_stderr, 4),
        "N_Samples":     n_samples,
    }


def parse_jsonl_file(filepath: str, tiers: dict) -> list[dict]:
    """
    Parse one _samples.jsonl file into a list of per-sample records.
    """
    records = []

    method, lang, model_name = parse_filename(filepath, "_samples.jsonl")

    if method is None:
        print(f"[!] Cannot parse filename: {os.path.basename(filepath)}, skipping.")
        return []

    ct         = model_name.endswith("_ct")
    if ct:
        model_name = model_name[:-3]  # strip the _ct suffix
    model_info = detect_model_info(model_name)
    tier       = tiers.get(lang, "Low_Zero")

    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                try:
                    sample = json.loads(line)
                except json.JSONDecodeError as e:
                    print(f"[!] Skipping malformed line in {os.path.basename(filepath)}: {e}")
                    continue

                doc = sample.get("doc", {})

                phenomenon     = doc.get("phenomenon", "Unknown")
                gram_feature   = doc.get("grammatical_feature", "Unknown")
                ungram_feature = doc.get("ungrammatical_feature", "Unknown")
                wo             = doc.get("wo", "Unknown")
                distance       = doc.get("distance", None)
                num_attr       = doc.get("num_attractors", 0)
                has_attr       = doc.get("has_attractors", False)
                num_congr      = doc.get("num_congruent_attractors", 0)
                num_incongr    = doc.get("num_incongruent_attractors", 0)
                certainty      = doc.get("agreement_certainty", "Unknown")
                weight         = doc.get("sample_weight", 1.0)

                correct_word = str(doc.get("head", ""))
                wrong_word   = str(doc.get("swap_head", ""))

                doc_id   = sample.get("doc_id")
                acc      = sample.get("acc", None)
                acc_norm = sample.get("acc_norm", None)

                target = sample.get("target", None)
                resps  = sample.get("filtered_resps", [])

                if target is not None and len(resps) == 2:
                    logprob_correct = resps[target][0]
                    logprob_wrong   = resps[1 - target][0]
                else:
                    logprob_correct = None
                    logprob_wrong   = None

                records.append({
                    "Language":                   lang,
                    "Model_Full":                 model_info["model_short"],
                    "Model_Family":               model_info["family"],
                    "Size":                       model_info["size"],
                    "Type":                       model_info["m_type"],
                    "CT":                         ct,
                    "Method":                     method,
                    "Resource_Tier":              tier,
                    "Doc_ID":                     doc_id,
                    "Phenomenon":                 phenomenon,
                    "Grammatical_Feature":        gram_feature,
                    "Ungrammatical_Feature":      ungram_feature,
                    "WO":                         wo,
                    "Distance":                   distance,
                    "Num_Attractors":             num_attr,
                    "Has_Attractors":             has_attr,
                    "Num_Congruent_Attractors":   num_congr,
                    "Num_Incongruent_Attractors": num_incongr,
                    "Agreement_Certainty":        certainty,
                    "Sample_Weight":              weight,
                    "Acc":                        acc,
                    "Acc_Norm":                   acc_norm,
                    "LogProb_Correct":            logprob_correct,
                    "LogProb_Wrong":              logprob_wrong,
                    "Correct_Word":               correct_word,
                    "Wrong_Word":                 wrong_word,
                })

    except Exception as e:
        print(f"[!] Failed to read {os.path.basename(filepath)}: {e}")
        return []

    return records


def main():
    args  = parse_args()
    tiers = load_resource_tiers(args.tier_file)

    print(f"[*] Scanning directory: {args.target_dir}")

    all_json_files  = glob.glob(os.path.join(args.target_dir, "**", "results_*.json"),  recursive=True)
    all_jsonl_files = glob.glob(os.path.join(args.target_dir, "**", "*_samples.jsonl"), recursive=True)

    all_json_files = [f for f in all_json_files if "samples" not in os.path.basename(f)]

    print(f"[*] Found {len(all_json_files)} aggregate .json files.")
    print(f"[*] Found {len(all_jsonl_files)} sample .jsonl files.")

    agg_records = []
    for filepath in tqdm(all_json_files, desc="Parsing .json files"):
        record = parse_json_file(filepath, tiers)
        if record is not None:
            agg_records.append(record)
    print(f"[*] Parsed {len(agg_records)} valid aggregate records.")

    SIZE_ORDER = {s: i for i, s in enumerate([
        "0.6B", "0.8B", "1B", "1.7B", "2B", "3B", "3.35B", "4B", "8B", "9B",
        "12B", "14B", "27B", "30B-A3B", "32B", "35B-A3B",
        "E2B", "E4B", "26B-A4B", "31B",  # Gemma 4
    ])}

    agg_records.sort(key=lambda x: (
        x["Model_Family"],
        SIZE_ORDER.get(x["Size"], 999),
        x["Type"] == "PT",
        x["CT"],
        x["Language"],
        x["Method"],
    ))

    agg_output = os.path.join(args.target_dir, "aggregate_summary.csv")
    if agg_records:
        with open(agg_output, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=AGG_FIELDS)
            writer.writeheader()
            writer.writerows(agg_records)
        print(f"\n[SUCCESS] Aggregate CSV: {agg_output} ({len(agg_records)} rows)")
    else:
        print("[!] No aggregate records to write.")

    if not args.skip_samples:
        sample_output     = os.path.join(args.target_dir, "samples_summary.parquet")
        total_sample_rows = 0
        parquet_writer    = None

        for filepath in tqdm(sorted(all_jsonl_files), desc="Parsing .jsonl files"):
            records = parse_jsonl_file(filepath, tiers)
            if not records:
                continue

            df = pd.DataFrame(records, columns=SAMPLE_FIELDS)
            df["Grammatical_Feature"]   = df["Grammatical_Feature"].astype(str)
            df["Ungrammatical_Feature"] = df["Ungrammatical_Feature"].astype(str)

            table = pa.Table.from_pandas(df, schema=SAMPLE_SCHEMA, preserve_index=False)

            if parquet_writer is None:
                parquet_writer = pq.ParquetWriter(sample_output, SAMPLE_SCHEMA)

            parquet_writer.write_table(table)
            total_sample_rows += len(records)

        if parquet_writer is not None:
            parquet_writer.close()
            print(f"[SUCCESS] Samples Parquet: {sample_output} ({total_sample_rows} rows)")
        else:
            print("[!] No sample records found.")
    else:
        print("[*] Skipping .jsonl files (--skip_samples flag set).")


if __name__ == "__main__":
    main()