"""Write the per-item records in the form that is released.

`samples_summary.parquet` repeats every item's properties once per model variant
and evaluation method -- 48 times over for Gemma 4. This splits them into an
item table, shared by all six families, and one table of evaluation records per
family, which halves the size without dropping a single value.

Rejoin them on (Language, Doc_ID); `models.csv` carries the family, size and
variant of each model name.
"""
import argparse
import os

import pandas as pd
import pyarrow.parquet as pq

FAMILIES = ["gemma3", "gemma4", "llama", "qwen3", "qwen35", "tinyaya"]

ITEM_COLUMNS = ["Language", "Doc_ID", "Resource_Tier", "Phenomenon",
                "Grammatical_Feature", "Ungrammatical_Feature", "WO", "Distance",
                "Num_Attractors", "Has_Attractors", "Num_Congruent_Attractors",
                "Num_Incongruent_Attractors", "Agreement_Certainty", "Sample_Weight",
                "Correct_Word", "Wrong_Word"]
RUN_COLUMNS = ["Language", "Doc_ID", "Model_Full", "Method", "CT", "Acc", "Acc_Norm",
               "LogProb_Correct", "LogProb_Wrong"]
MODEL_COLUMNS = ["Model_Full", "Model_Family", "Size", "Type", "CT"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--out_dir", default="data")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    models = []
    for i, family in enumerate(FAMILIES):
        table = pq.read_table(f"{args.results_dir}/{family}/samples_summary.parquet")
        if i == 0:
            items = (table.select(ITEM_COLUMNS).to_pandas()
                     .drop_duplicates(subset=["Language", "Doc_ID"])
                     .sort_values(["Language", "Doc_ID"]).reset_index(drop=True))
            items.to_parquet(f"{args.out_dir}/items.parquet",
                             compression="zstd", compression_level=9, index=False)
            print(f"items.parquet: {len(items)} items")
        path = f"{args.out_dir}/runs_{family}.parquet"
        pq.write_table(table.select(RUN_COLUMNS), path,
                       compression="zstd", compression_level=9)
        models.append(table.select(MODEL_COLUMNS).to_pandas().drop_duplicates())
        print(f"runs_{family}.parquet: {table.num_rows} records, "
              f"{os.path.getsize(path) / 1e6:.1f} MB")

    m = pd.concat(models).drop_duplicates().sort_values(["Model_Family", "Model_Full", "CT"])
    m.to_csv(f"{args.out_dir}/models.csv", index=False)
    print(f"models.csv: {len(m)} model variants")


if __name__ == "__main__":
    main()
