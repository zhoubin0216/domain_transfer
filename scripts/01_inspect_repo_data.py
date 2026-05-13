from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "Dataset"
OUT_DIR = ROOT / "outputs" / "metadata"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CONFIGS = [
    ("western", "h", "cnn"),
    ("western", "h", "vit"),
    ("western", "l", "cnn"),
    ("western", "l", "vit"),
    ("chinese", "h", "cnn"),
    ("chinese", "h", "vit"),
    ("chinese", "l", "cnn"),
    ("chinese", "l", "vit"),
]

def main():
    summary = {
        "npz_checks": [],
        "domain_overview": {}
    }

    print("=" * 80)
    print("STEP A: Inspect NPZ feature files")
    print("=" * 80)

    # 1) check every npz
    for domain, scale, model in CONFIGS:
        npz_path = DATASET_DIR / f"{domain}_features_{scale}_{model}.npz"
        csv_path = DATASET_DIR / f"dataset_cut_{scale}" / f"{domain}_landscape_mapping.csv"

        if not npz_path.exists():
            raise FileNotFoundError(f"Missing npz: {npz_path}")
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing csv: {csv_path}")

        data = np.load(npz_path, allow_pickle=True)
        features = data["features"]
        labels = data["labels"]
        filenames = data["filenames"]

        df = pd.read_csv(csv_path)
        total_patches_csv = int(df["Total_Patches"].sum())

        row = {
            "domain": domain,
            "scale": scale,
            "model": model,
            "num_feature_rows": int(features.shape[0]),
            "feature_dim": int(features.shape[1]),
            "num_labels": int(labels.shape[0]),
            "num_filenames": int(filenames.shape[0]),
            "num_paintings": int(df.shape[0]),
            "total_patches_from_csv": total_patches_csv,
            "feature_rows_match_csv": int(features.shape[0]) == total_patches_csv,
        }
        summary["npz_checks"].append(row)

        print(f"\n[{domain} | {scale} | {model}]")
        print(f"  features shape: {features.shape}")
        print(f"  labels shape:   {labels.shape}")
        print(f"  filenames shape:{filenames.shape}")
        print(f"  paintings in csv: {df.shape[0]}")
        print(f"  total patches in csv: {total_patches_csv}")
        print(f"  match: {features.shape[0] == total_patches_csv}")

    print("\n" + "=" * 80)
    print("STEP B: Domain-level painting overview (using high-res mapping as canonical)")
    print("=" * 80)

    # 2) domain-level overview (use high-res csv as canonical because filenames match across h/l)
    for domain in ["western", "chinese"]:
        csv_h = DATASET_DIR / "dataset_cut_h" / f"{domain}_landscape_mapping.csv"
        csv_l = DATASET_DIR / "dataset_cut_l" / f"{domain}_landscape_mapping.csv"

        df_h = pd.read_csv(csv_h)
        df_l = pd.read_csv(csv_l)

        names_h = set(df_h["Original_Filename"].tolist())
        names_l = set(df_l["Original_Filename"].tolist())

        if names_h != names_l:
            raise ValueError(f"{domain}: high and low mappings do not contain the same paintings")

        class_counts = df_h["Category"].value_counts().sort_index().to_dict()

        summary["domain_overview"][domain] = {
            "num_paintings": int(df_h.shape[0]),
            "classes": sorted(df_h["Category"].unique().tolist()),
            "class_counts": {k: int(v) for k, v in class_counts.items()},
            "same_paintings_in_h_and_l": True,
            "high_total_patches": int(df_h["Total_Patches"].sum()),
            "low_total_patches": int(df_l["Total_Patches"].sum()),
        }

        print(f"\n[{domain}]")
        print(f"  num paintings: {df_h.shape[0]}")
        print(f"  classes: {sorted(df_h['Category'].unique().tolist())}")
        print(f"  class counts: {class_counts}")
        print(f"  high total patches: {int(df_h['Total_Patches'].sum())}")
        print(f"  low total patches:  {int(df_l['Total_Patches'].sum())}")
        print(f"  same paintings in h/l: {names_h == names_l}")

    # 3) save summary
    out_json = OUT_DIR / "repo_data_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 80)
    print(f"Saved summary to: {out_json}")
    print("=" * 80)

if __name__ == "__main__":
    main()
