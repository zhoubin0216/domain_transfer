from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TRANSFER_DIR = ROOT / "outputs" / "transfer"
IN_DOMAIN_CSV = ROOT / "outputs" / "summary" / "in_domain_results_summary.csv"
BEST_CSV = ROOT / "outputs" / "summary" / "best_setups_by_model_domain.csv"
OUT_DIR = ROOT / "outputs" / "summary"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    if not TRANSFER_DIR.exists():
        raise FileNotFoundError(f"Transfer directory not found: {TRANSFER_DIR}")
    if not IN_DOMAIN_CSV.exists():
        raise FileNotFoundError(f"In-domain summary not found: {IN_DOMAIN_CSV}")
    if not BEST_CSV.exists():
        raise FileNotFoundError(f"Best setup CSV not found: {BEST_CSV}")

    in_df = pd.read_csv(IN_DOMAIN_CSV)
    best_df = pd.read_csv(BEST_CSV)

    rows = []

    for run_dir in sorted(TRANSFER_DIR.iterdir()):
        if not run_dir.is_dir():
            continue

        metrics_path = run_dir / "metrics.json"
        if not metrics_path.exists():
            continue

        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)

        model = metrics["model"]
        source_domain = metrics["source_domain"]
        target_domain = metrics["target_domain"]
        source_experiment_name = metrics["source_experiment_name"]
        scale = metrics["scale"]

        transfer_acc = metrics["test_painting_metrics"]["accuracy"]
        transfer_f1 = metrics["test_painting_metrics"]["macro_f1"]

        # Same-scale direct baseline on target domain
        same_scale_df = in_df[
            (in_df["model"] == model) &
            (in_df["domain"] == target_domain) &
            (in_df["scale"] == scale) &
            (in_df["train_pct"] == 100)
        ]
        if len(same_scale_df) != 1:
            raise ValueError(f"Could not uniquely find same-scale baseline for {run_dir.name}")
        same_scale_row = same_scale_df.iloc[0]

        # best direct baseline on target domain
        best_target_df = best_df[
            (best_df["model"] == model) &
            (best_df["domain"] == target_domain)
        ]
        if len(best_target_df) != 1:
            raise ValueError(f"Could not uniquely find best target baseline for {run_dir.name}")
        best_target_row = best_target_df.iloc[0]

        row = {
            "run_name": metrics["run_name"],
            "model": model,
            "source_domain": source_domain,
            "target_domain": target_domain,
            "source_experiment_name": source_experiment_name,
            "scale": scale,

            "transfer_test_painting_accuracy": transfer_acc,
            "transfer_test_painting_macro_f1": transfer_f1,

            "same_scale_target_baseline_experiment": same_scale_row["experiment_name"],
            "same_scale_target_baseline_accuracy": same_scale_row["test_painting_accuracy"],
            "same_scale_target_baseline_macro_f1": same_scale_row["test_painting_macro_f1"],
            "delta_vs_same_scale_accuracy": transfer_acc - same_scale_row["test_painting_accuracy"],
            "delta_vs_same_scale_macro_f1": transfer_f1 - same_scale_row["test_painting_macro_f1"],

            "best_target_baseline_experiment": best_target_row["experiment_name"],
            "best_target_baseline_accuracy": best_target_row["test_painting_accuracy"],
            "best_target_baseline_macro_f1": best_target_row["test_painting_macro_f1"],
            "delta_vs_best_target_accuracy": transfer_acc - best_target_row["test_painting_accuracy"],
            "delta_vs_best_target_macro_f1": transfer_f1 - best_target_row["test_painting_macro_f1"],
        }
        rows.append(row)

    if len(rows) == 0:
        raise RuntimeError("No transfer metrics found.")

    df = pd.DataFrame(rows).sort_values(["model", "source_domain", "target_domain"]).reset_index(drop=True)

    out_csv = OUT_DIR / "transfer_results_summary.csv"
    df.to_csv(out_csv, index=False)

    print("=" * 100)
    print(f"Saved transfer summary: {out_csv}")
    print("\nTransfer summary table:")
    print(df.to_string(index=False))
    print("=" * 100)


if __name__ == "__main__":
    main()
