# multiblimp_eval

Evaluation and analysis code for multilingual subject-verb agreement in LLMs, using
[MultiBLiMP](https://huggingface.co/datasets/jumelet/multiblimp) (101 languages).

We evaluate base and post-trained checkpoints from six model families
(Gemma 3, Gemma 4, Llama 3.1/3.2, Qwen3, Qwen3.5, TinyAya) under four evaluation
paradigms, and analyze the **linguistic alignment tax** (base → post-trained
degradation) and the **inarticulate gap** (direct vs. metalinguistic performance)
across language resource tiers.

## Evaluation paradigms

| Method | Description |
|--------|-------------|
| `direct` | Minimal-pair log-probability comparison |
| `prompt` | English meta-instruction prepended |
| `native_prompt` | In-language meta-instruction (`scripts/native_prompts.json`) |
| `meta` | Metalinguistic judgment (choose sentence 1 or 2) |

Instruction-tuned models can be run with or without the chat template (`_ct` file suffix).

## Setup

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
# Evaluate a model on all languages and methods
python scripts/eval_tool.py \
    --model Qwen/Qwen3-0.6B-Base \
    --langs all \
    --methods direct prompt native_prompt meta \
    --output_dir results/qwen3

# IT models with chat template
python scripts/eval_tool.py --model google/gemma-3-4b-it --apply_chat_template ...

# Aggregate raw JSON results into summary CSV + per-sample parquet
python scripts/generate_summary_table.py --target_dir results/qwen3
```

A SLURM array-job template is provided in `examples/slurm_eval_template.sh`.

To regenerate the figures and tables in the paper and check them against the
published values:

```bash
python scripts/paper/make_figure_data.py
python scripts/paper/make_tables.py
cd scripts/paper && python verify_all.py --results_dir ../../results --lang2size ../../data/lang2size.json
```

`scripts/paper/README.md` documents the conventions these scripts follow.

## Repository structure

```
scripts/
  eval_tool.py                  # main evaluation tool (lm-eval based)
  generate_summary_table.py     # aggregate raw results -> CSV + parquet
  generate_appendix_accuracy.py # per-language accuracy tables for the appendix
  native_prompts.json           # in-language meta-instructions for 101 languages
  paper/                        # regenerate and check every figure and table in the paper
notebooks/                      # the analyses reported in the paper
data/
  items.parquet                 # the 121,305 MultiBLiMP items and their properties
  runs_<family>.parquet         # 33,480,180 per-item evaluation records, six files
  models.csv                    # 69 model variants -> family, size, base/PT, chat template
  lang2size.json                # per-language token counts from a 3.9T-token split of Common Crawl (resource tiers)
results/<family>/aggregate_summary.csv  # aggregated per-(language, model, method) results
```

## Data and naming conventions

- `Type` column: `base` = pretrained checkpoint (`CT=False`), `PT` = post-trained
  checkpoint (`CT=True` when the chat template is applied).
- Aggregated results (`aggregate_summary.csv`) are included per family, and so are
  the per-item records. `data/items.parquet` holds the 121,305 items and their
  properties once; `data/runs_<family>.parquet` holds the 33,480,180 evaluation
  records, one per (item, model variant, method), each with accuracy and both
  sentence log-probabilities. Rejoin them on (`Language`, `Doc_ID`).
  `generate_summary_table.py` writes the same content as a single
  `samples_summary.parquet` per family, with the item properties repeated once per
  record; `scripts/paper/build_release_data.py` is what splits those into the two
  tables released here.
- Resource tiers (Super High / High / Mid / Low-Zero) are assigned from
  per-language token counts computed on a 3.9T-token split of Common Crawl
  (Kargaran et al., 2024; see the MultiBLiMP paper §6.3), stored in
  `data/lang2size.json`.

## Provenance

- `scripts/native_prompts.json` was machine-translated (Gemini 3.0 Pro) and
  subsequently verified (Claude Opus 4.6); for a small set of ancient/extinct
  languages a representative in-language sentence is used instead of a translation.
- The MultiBLiMP benchmark is by
  [Jumelet et al.](https://github.com/jumelet/multiblimp)

## License

Apache-2.0 (see `LICENSE`).

## Citation

Zhanyu Chen and Jaap Jumelet. 2026. Assessing the Impact of Language Disparity on
Multilingual Linguistic Ability in Large Language Models. In *Proceedings of the
2026 Conference on Empirical Methods in Natural Language Processing*.
