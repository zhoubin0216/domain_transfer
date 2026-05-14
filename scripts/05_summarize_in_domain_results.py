from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE_DIR = ROOT / "outputs" / "baselines"
OUT_DIR = ROOT / "outputs" / "summary"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def parse_exp_name(exp_name: str):
    # format: model_domain_scale_trainpct
    parts = exp_name.split("_")
    model = parts[0]
    domain = parts[1]
    scale = parts[2]
    train_pct = int(parts[3])
    return model, domain, scale, train_pct


def main():
    rows = []

    for exp_dir in sorted(BASE_DIR.iterdir()):
        if not exp_dir.is_dir():
            continue

        metrics_path = exp_dir / "metrics.json"
        if not metrics_path.exists():
            continue

        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)

        exp_name = metrics["experiment_name"]
        model, domain, scale, train_pct = parse_exp_name(exp_name)

        row = {
            "experiment_name": exp_name,
            "model": model,
            "domain": domain,
            "scale": scale,
            "train_pct": train_pct,
            "num_train_patches": metrics["data_summary"]["num_train_patches"],
            "num_test_patches": metrics["data_summary"]["num_test_patches"],
            "num_train_paintings": metrics["data_summary"]["num_train_paintings"],
            "num_test_paintings": metrics["data_summary"]["num_test_paintings"],
            "train_patch_accuracy": metrics["train_patch_metrics"]["accuracy"],
            "train_patch_macro_f1": metrics["train_patch_metrics"]["macro_f1"],
            "test_painting_accuracy": metrics["test_painting_metrics"]["accuracy"],
            "test_painting_macro_f1": metrics["test_painting_metrics"]["macro_f1"],
        }
        rows.append(row)

    if len(rows) == 0:
        raise RuntimeError("No experiment results found in outputs/baselines/")

    df = pd.DataFrame(rows)
    df = df.sort_values(["model", "domain", "train_pct", "scale"]).reset_index(drop=True)

    summary_csv = OUT_DIR / "in_domain_results_summary.csv"
    df.to_csv(summary_csv, index=False)

    # pick best setup for each (model, domain) using test painting macro-F1
    best_df = (
        df.sort_values(
            ["model", "domain", "test_painting_macro_f1", "test_painting_accuracy"],
            ascending=[True, True, False, False]
        )
        .groupby(["model", "domain"], as_index=False)
        .first()
    )

    best_csv = OUT_DIR / "best_setups_by_model_domain.csv"
    best_df.to_csv(best_csv, index=False)

    print("=" * 80)
    print("Saved summary:")
    print(summary_csv)
    print("\nSaved best setups:")
    print(best_csv)
    print("\nFull summary table:")
    print(df.to_string(index=False))
    print("\nBest setups:")
    print(best_df.to_string(index=False))
    print("=" * 80)


if __name__ == "__main__":
    main()
