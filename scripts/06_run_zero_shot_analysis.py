from pathlib import Path
import sys
import json

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.experiment_utils import (
    get_device,
    build_train_test_arrays,
    MLPClassifier,
    predict_patch_probabilities,
    aggregate_patch_probs_to_paintings,
)

BEST_CSV = ROOT / "outputs" / "summary" / "best_setups_by_model_domain.csv"
ZERO_DIR = ROOT / "outputs" / "zero_shot"
ZERO_DIR.mkdir(parents=True, exist_ok=True)


def load_checkpoint(ckpt_path):
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location="cpu")
    return ckpt


def other_domain(domain: str) -> str:
    return "chinese" if domain == "western" else "western"


def plot_bar(series, title, xlabel, ylabel, save_path, rotate_xticks=False):
    plt.figure(figsize=(7, 5))
    ax = sns.barplot(x=series.index, y=series.values)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if rotate_xticks:
        plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_grouped_stacked_bar(df, title, xlabel, ylabel, save_path):
    ax = df.plot(kind="bar", stacked=True, figsize=(8, 5), colormap="tab20")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    plt.xticks(rotation=20, ha="right")
    plt.legend(title="Predicted source class", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_heatmap(df, title, save_path):
    plt.figure(figsize=(8, 5))
    sns.heatmap(df, annot=True, fmt=".3f", cmap="Blues")
    plt.title(title)
    plt.xlabel("Source class")
    plt.ylabel("Target true class")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def main():
    if not BEST_CSV.exists():
        raise FileNotFoundError(f"Best-setup CSV not found: {BEST_CSV}")

    best_df = pd.read_csv(BEST_CSV)
    all_rows = []

    for _, row in best_df.iterrows():
        model = row["model"]
        source_domain = row["domain"]
        source_exp_name = row["experiment_name"]
        scale = row["scale"]
        target_domain = other_domain(source_domain)

        print("\n" + "=" * 100)
        print(f"Zero-shot: {source_exp_name}  ==>  target={target_domain}")
        print("=" * 100)

        ckpt_path = ROOT / "outputs" / "baselines" / source_exp_name / "model.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        ckpt = load_checkpoint(ckpt_path)
        source_class_names = ckpt["class_names"]

        model_obj = MLPClassifier(
            input_dim=ckpt["input_dim"],
            hidden_dim1=ckpt["hidden_dim1"],
            hidden_dim2=ckpt["hidden_dim2"],
            num_classes=len(source_class_names),
            dropout=ckpt["dropout"],
        )
        model_obj.load_state_dict(ckpt["model_state_dict"])

        device = get_device()
        model_obj.to(device)
        model_obj.eval()

        # Load target-domain test patches using the SAME model type and SAME resolution scale
        bundle = build_train_test_arrays(
            domain=target_domain,
            scale=scale,
            model_type=model,
            train_pct=100,   # test split is the same regardless; 100 is just a convenient entry point
            seed=42,
        )

        X_test = bundle["X_test"]
        test_df = bundle["test_df"]

        # Zero-shot uses source normalization because the source classifier is reused directly
        train_mean = np.array(ckpt["train_mean"], dtype=np.float32)
        train_std = np.array(ckpt["train_std"], dtype=np.float32)
        train_std[train_std < 1e-8] = 1.0

        X_test_std = ((X_test - train_mean) / train_std).astype(np.float32)

        patch_probs = predict_patch_probabilities(
            model=model_obj,
            X=X_test_std,
            batch_size=128,
            device=device,
        )

        painting_df = aggregate_patch_probs_to_paintings(
            patch_probs=patch_probs,
            patch_df=test_df,
            class_names=source_class_names,
        )

        run_name = f"{source_exp_name}__to__{target_domain}"
        out_dir = ZERO_DIR / run_name
        out_dir.mkdir(parents=True, exist_ok=True)

        # Save raw painting-level predictions
        painting_csv = out_dir / "painting_level_predictions.csv"
        painting_df.to_csv(painting_csv, index=False)

        # 1) Distribution of source-class assignments on target paintings
        pred_dist = painting_df["pred_category"].value_counts(normalize=True).sort_index()
        pred_dist_csv = out_dir / "predicted_source_class_distribution.csv"
        pred_dist.to_csv(pred_dist_csv, header=["proportion"])

        plot_bar(
            pred_dist,
            title=f"Predicted source-class distribution\n{source_exp_name} -> {target_domain}",
            xlabel="Predicted source class",
            ylabel="Proportion of target paintings",
            save_path=out_dir / "predicted_source_class_distribution.png",
            rotate_xticks=True,
        )

        # 2) Average probability distribution across target paintings
        prob_cols = [f"prob_{c}" for c in source_class_names]
        avg_probs = painting_df[prob_cols].mean(axis=0)
        avg_probs.index = [c.replace("prob_", "") for c in avg_probs.index]
        avg_probs_csv = out_dir / "average_probability_distribution.csv"
        avg_probs.to_csv(avg_probs_csv, header=["mean_probability"])

        plot_bar(
            avg_probs,
            title=f"Average probability distribution\n{source_exp_name} -> {target_domain}",
            xlabel="Source class",
            ylabel="Mean probability on target paintings",
            save_path=out_dir / "average_probability_distribution.png",
            rotate_xticks=True,
        )

        # 3a) Grouped distribution by target true class (argmax assignments)
        grouped_pred = pd.crosstab(
            painting_df["true_category"],
            painting_df["pred_category"],
            normalize="index"
        ).sort_index()

        grouped_pred_csv = out_dir / "grouped_predicted_distribution_by_target_class.csv"
        grouped_pred.to_csv(grouped_pred_csv)

        plot_grouped_stacked_bar(
            grouped_pred,
            title=f"Grouped predicted distribution by target true class\n{source_exp_name} -> {target_domain}",
            xlabel="Target true class",
            ylabel="Proportion",
            save_path=out_dir / "grouped_predicted_distribution_by_target_class.png",
        )

        # 3b) Grouped average probability distribution by target true class
        grouped_avg_probs = painting_df.groupby("true_category")[prob_cols].mean().sort_index()
        grouped_avg_probs.columns = [c.replace("prob_", "") for c in grouped_avg_probs.columns]
        grouped_avg_probs_csv = out_dir / "grouped_average_probability_by_target_class.csv"
        grouped_avg_probs.to_csv(grouped_avg_probs_csv)

        plot_heatmap(
            grouped_avg_probs,
            title=f"Grouped average probabilities by target true class\n{source_exp_name} -> {target_domain}",
            save_path=out_dir / "grouped_average_probability_by_target_class.png",
        )

        metadata = {
            "run_name": run_name,
            "model": model,
            "source_domain": source_domain,
            "target_domain": target_domain,
            "source_experiment_name": source_exp_name,
            "scale": scale,
            "source_class_names": source_class_names,
            "num_target_test_paintings": int(painting_df.shape[0]),
        }
        with open(out_dir / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

        # small row for overall summary
        top_pred_class = pred_dist.idxmax()
        top_pred_prop = float(pred_dist.max())
        top_avg_class = avg_probs.idxmax()
        top_avg_prob = float(avg_probs.max())

        all_rows.append({
            "run_name": run_name,
            "model": model,
            "source_domain": source_domain,
            "target_domain": target_domain,
            "source_experiment_name": source_exp_name,
            "scale": scale,
            "num_target_test_paintings": int(painting_df.shape[0]),
            "top_predicted_source_class": top_pred_class,
            "top_predicted_source_class_proportion": top_pred_prop,
            "top_average_probability_class": top_avg_class,
            "top_average_probability": top_avg_prob,
        })

        print(f"Saved zero-shot analysis to: {out_dir}")
        print("Top predicted source class distribution:")
        print(pred_dist)
        print("\nTop average probability distribution:")
        print(avg_probs)

    summary_df = pd.DataFrame(all_rows)
    summary_csv = ROOT / "outputs" / "summary" / "zero_shot_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    print("\n" + "=" * 100)
    print("All zero-shot analyses finished.")
    print(f"Saved summary: {summary_csv}")
    print(summary_df.to_string(index=False))
    print("=" * 100)


if __name__ == "__main__":
    main()
