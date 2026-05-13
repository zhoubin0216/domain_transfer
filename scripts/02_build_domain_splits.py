from pathlib import Path
import json
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "Dataset"
OUT_DIR = ROOT / "outputs" / "splits"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
TEST_SIZE = 0.20
LOW_LABEL_FRAC = 0.10

def build_domain_split(domain: str):
    csv_h = DATASET_DIR / "dataset_cut_h" / f"{domain}_landscape_mapping.csv"
    csv_l = DATASET_DIR / "dataset_cut_l" / f"{domain}_landscape_mapping.csv"

    df_h = pd.read_csv(csv_h)
    df_l = pd.read_csv(csv_l)

    names_h = set(df_h["Original_Filename"].tolist())
    names_l = set(df_l["Original_Filename"].tolist())

    if names_h != names_l:
        raise ValueError(f"{domain}: high/low mappings do not contain the same paintings")

    # Use high-res mapping as canonical painting list
    paintings = df_h[["Original_Filename", "Category"]].copy()

    # 80/20 split at painting level
    train_df, test_df = train_test_split(
        paintings,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=paintings["Category"]
    )

    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # 10% low-label subset inside training paintings, stratified by class manually
    low_label_parts = []
    for cls_name, group in train_df.groupby("Category", sort=True):
        n_total = len(group)
        n_keep = max(1, round(n_total * LOW_LABEL_FRAC))
        sampled = group.sample(n=n_keep, random_state=RANDOM_SEED)
        low_label_parts.append(sampled)

    train_10_df = pd.concat(low_label_parts, axis=0).reset_index(drop=True)

    # Sort for reproducibility / readability
    train_df = train_df.sort_values(["Category", "Original_Filename"]).reset_index(drop=True)
    test_df = test_df.sort_values(["Category", "Original_Filename"]).reset_index(drop=True)
    train_10_df = train_10_df.sort_values(["Category", "Original_Filename"]).reset_index(drop=True)

    split = {
        "domain": domain,
        "random_seed": RANDOM_SEED,
        "test_size": TEST_SIZE,
        "low_label_frac": LOW_LABEL_FRAC,
        "classes": sorted(paintings["Category"].unique().tolist()),
        "train_paintings": train_df["Original_Filename"].tolist(),
        "test_paintings": test_df["Original_Filename"].tolist(),
        "train_10pct_paintings": train_10_df["Original_Filename"].tolist(),
        "train_class_counts": train_df["Category"].value_counts().sort_index().to_dict(),
        "test_class_counts": test_df["Category"].value_counts().sort_index().to_dict(),
        "train_10pct_class_counts": train_10_df["Category"].value_counts().sort_index().to_dict(),
    }

    # Save json
    out_json = OUT_DIR / f"{domain}_split_seed{RANDOM_SEED}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(split, f, ensure_ascii=False, indent=2)

    # Save csvs for readability
    train_df.to_csv(OUT_DIR / f"{domain}_train_paintings.csv", index=False)
    test_df.to_csv(OUT_DIR / f"{domain}_test_paintings.csv", index=False)
    train_10_df.to_csv(OUT_DIR / f"{domain}_train_10pct_paintings.csv", index=False)

    print("\n" + "=" * 80)
    print(f"[{domain}]")
    print(f"train paintings: {len(train_df)}")
    print(f"test paintings:  {len(test_df)}")
    print(f"10% train paintings: {len(train_10_df)}")
    print(f"train class counts:\n{train_df['Category'].value_counts().sort_index()}")
    print(f"test class counts:\n{test_df['Category'].value_counts().sort_index()}")
    print(f"10% train class counts:\n{train_10_df['Category'].value_counts().sort_index()}")
    print(f"saved json: {out_json}")

def main():
    for domain in ["western", "chinese"]:
        build_domain_split(domain)

if __name__ == "__main__":
    main()
