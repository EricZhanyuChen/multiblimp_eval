import argparse
import tempfile
import shutil
import torch
import lm_eval
from lm_eval import tasks
from lm_eval.api.registry import get_model
import json
import os
import uuid
import yaml
import random
import time
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from datetime import datetime
from datasets import get_dataset_config_names
import pycountry

random.seed(42)


def get_language_name(iso_code):
    """Get the official English full name of a language from its ISO 639-3 code."""
    manual_fixes = {"eng": "English", "deu": "German", "chu": "Old Church Slavonic"}
    if iso_code in manual_fixes:
        return manual_fixes[iso_code]
    lang = pycountry.languages.get(alpha_3=iso_code)
    return lang.name if lang else iso_code


def log(msg):
    """Print with timestamp and immediate flush for real-time log visibility."""
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description="MultiBLiMP Batch Evaluation Tool")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument(
        "--langs", type=str, nargs="+", required=True,
        help="Language ISO codes to evaluate, or 'all' to fetch all MultiBLiMP configs."
    )
    parser.add_argument(
        "--methods", type=str, nargs="+",
        default=["direct", "prompt", "native_prompt", "meta"],
        choices=["direct", "prompt", "meta", "native_prompt"],
        help="Evaluation methods to run."
    )
    parser.add_argument("--batch_size", type=str, default="auto")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--native_json", type=str, default="scripts/native_prompts.json")
    parser.add_argument(
        "--quantization", type=str, default=None, choices=["4bit", "8bit"],
        help="Use 4-bit or 8-bit quantization."
    )
    parser.add_argument(
        "--apply_chat_template",
        action="store_true",
        default=False,
        help="Apply chat template to prompts via lm_eval."
    )
    parser.add_argument(
        "--enable_thinking",
        action="store_true",
        default=False,
        help="Enable thinking mode when using chat template (default: disabled)."
    )
    parser.add_argument(
        "--no_skip",
        action="store_true",
        default=False,
        help="Disable skipping existing results and rerun everything."
    )

    return parser.parse_args()


def generate_yaml_config(lang, method, native_json_path, temp_dir, apply_chat_template=False):
    """Write a single YAML task config into temp_dir and return its path and task name."""
    full_lang_name = get_language_name(lang)
    unique_id = uuid.uuid4().hex[:8]
    custom_task_name = f"multiblimp_{lang}_{method}_{unique_id}"

    native_prompts = {}
    if os.path.exists(native_json_path):
        with open(native_json_path, "r", encoding="utf-8") as f:
            native_prompts = json.load(f)
    else:
        log(f"CRITICAL WARNING: {native_json_path} NOT FOUND!")

    jinja_logic = (
        "{% set flip = (sen|length % 2) == 1 %}"
        "{% set choices = [wrong_sen, sen] if flip else [sen, wrong_sen] %}"
    )

    base_config = {
        "task": custom_task_name,
        "tag": "multiblimp_custom",
        "dataset_path": "jumelet/multiblimp",
        "dataset_name": lang,
        "output_type": "multiple_choice",
        "test_split": "train",
        "num_fewshot": 0,
        "metadata": {"version": 1.0},
        "metric_list": [
            {"metric": "acc", "aggregation": "mean", "higher_is_better": True},
            {"metric": "acc_norm", "aggregation": "mean", "higher_is_better": True},
        ],
    }

    base_config["doc_to_target"] = jinja_logic + "{{1 if flip else 0}}"

    if method == "direct":
        base_config["doc_to_text"] = ""
        base_config["doc_to_choice"] = jinja_logic + "{{choices}}"

    elif method == "prompt":
        base_config["doc_to_text"] = f"The following is a sentence in {full_lang_name}. "
        base_config["doc_to_choice"] = jinja_logic + "{{choices}}"

    elif method == "native_prompt":
        if lang not in native_prompts:
            log(f"WARNING: No native prompt found for '{lang}', falling back to English prompt.")
        prompt_text = native_prompts.get(lang, f"The following is a sentence in {full_lang_name}. ")
        if not prompt_text.endswith(" "):
            prompt_text += " "
        base_config["doc_to_text"] = prompt_text
        base_config["doc_to_choice"] = jinja_logic + "{{choices}}"

    elif method == "meta":
        base_config["doc_to_text"] = (
            jinja_logic +
            f"Which of the following sentences is grammatically correct in {full_lang_name}? "
            "Only respond with 1 or 2 as your answer.\n\n"
            "1. {{choices[0]}}\n"
            "2. {{choices[1]}}\n\n"
            "Answer: "
        )
        base_config["doc_to_choice"] = ["1", "2"]

    yaml_path = os.path.join(temp_dir, "task.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(base_config, f, allow_unicode=True, sort_keys=False)

    return yaml_path, custom_task_name


def main():
    args = parse_args()
    start = time.time()

    # Resolve language list
    if len(args.langs) == 1 and args.langs[0] == "all":
        log("[*] Fetching language list from MultiBLiMP HuggingFace dataset...")
        languages = sorted(get_dataset_config_names("jumelet/multiblimp"))
        log(f"[*] Found {len(languages)} languages.")
    else:
        languages = args.langs

    methods = args.methods
    safe_model_name = args.model.replace("/", "_")
    if args.apply_chat_template:
        safe_model_name += "_ct"
    base_results_dir = args.output_dir if args.output_dir else "results"
    os.makedirs(base_results_dir, exist_ok=True)

    # Build list of (lang, method) pairs, skipping existing results
    all_pairs = [(lang, method) for lang in languages for method in methods]
    pending_pairs = []
    skipped = 0
    for lang, method in all_pairs:
        summary_path = os.path.join(
            base_results_dir,
            f"results_{method}_{lang}_{safe_model_name}.json"
        )
        samples_path = summary_path.replace(".json", "_samples.jsonl")  # per-sample records
        if not args.no_skip and os.path.exists(summary_path) and os.path.exists(samples_path):
            skipped += 1
        else:
            pending_pairs.append((lang, method))

    log(f"[*] Total: {len(all_pairs)} combinations | Existing: {skipped} | To run: {len(pending_pairs)}")

    if not pending_pairs:
        log("[*] All results already exist. Nothing to do.")
        return

    # Build quantization config
    bnb_config = None
    if args.quantization == "4bit":
        log("Enabling 4-bit quantization (NF4)...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    elif args.quantization == "8bit":
        log("Enabling 8-bit quantization (LLM.int8)...")
        bnb_config = BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_enable_fp32_cpu_offload=True,  # allow CPU-offloaded layers to stay in fp32
        )

    # Load model directly via HuggingFace, bypassing lm_eval's loader entirely.
    # This avoids lm_eval unpacking BitsAndBytesConfig into raw kwargs like
    # load_in_8bit=True, which newer model classes (e.g. Qwen3_5MoE) do not accept.
    hf_model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb_config,
        device_map={"": 0},
        trust_remote_code=True,
        torch_dtype=getattr(torch, args.dtype) if bnb_config is None else None,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    if args.apply_chat_template and not args.enable_thinking:
        if "Qwen" in args.model:
            tokenizer.chat_template = tokenizer.chat_template.replace(
                "enable_thinking is defined and enable_thinking is false",
                "enable_thinking is not defined or enable_thinking is false"
            )

    # Pass the already-instantiated model object to lm_eval.
    # When pretrained is an object (not a string), lm_eval skips from_pretrained entirely.
    lm_obj = get_model("hf")(
        pretrained=hf_model,
        tokenizer=tokenizer,
        batch_size=args.batch_size
    )
    log(f"[*] Model loaded in {time.time() - start:.1f}s.")

    # Evaluate each (lang, method) pair
    total = len(pending_pairs)
    for idx, (lang, method) in enumerate(pending_pairs, 1):
        iter_start = time.time()
        log(f"[{idx}/{total}] lang={lang} | method={method}")

        temp_dir = tempfile.mkdtemp(prefix="lmeval_")
        try:
            yaml_path, custom_task_name = generate_yaml_config(
                lang, method, args.native_json, temp_dir, args.apply_chat_template
            )

            task_manager = tasks.TaskManager(include_path=temp_dir)
            task_dict = task_manager.load_task_or_group([custom_task_name])

            raw_results = lm_eval.evaluate(lm=lm_obj, task_dict=task_dict, limit=None, apply_chat_template=args.apply_chat_template)

            summary_path = os.path.join(
                base_results_dir,
                f"results_{method}_{lang}_{safe_model_name}.json"
            )
            samples_path = summary_path.replace(".json", "_samples.jsonl")

            all_samples = raw_results.pop("samples", {})
            raw_results["custom_metadata"] = {
                "lang": lang,
                "method": method,
                "task_name": custom_task_name,
                "model_name": args.model,
                "apply_chat_template": args.apply_chat_template,
                "enable_thinking": args.enable_thinking if args.apply_chat_template else None,
            }

            with open(summary_path, "w", encoding="utf-8") as f:
                json.dump(raw_results, f, indent=4, ensure_ascii=False, default=str)

            if custom_task_name in all_samples:
                with open(samples_path, "w", encoding="utf-8") as f:
                    for sample in all_samples[custom_task_name]:
                        f.write(json.dumps(sample, ensure_ascii=False) + "\n")

            try:
                acc = raw_results["results"][custom_task_name]["acc,none"]
                log(f"Done in {time.time() - iter_start:.1f}s | acc={acc:.4f} | {os.path.basename(summary_path)}")
            except Exception:
                log(f"Done in {time.time() - iter_start:.1f}s | {os.path.basename(summary_path)}")

        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    elapsed = time.time() - start
    log(f"[*] All done in {elapsed:.0f}s ({elapsed/60:.1f}min)")


if __name__ == "__main__":
    main()